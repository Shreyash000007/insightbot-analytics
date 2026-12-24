"""Ordered Gemini -> Groq fallback with credential-free request telemetry."""
from __future__ import annotations

import os
import json
import math
from threading import RLock
import time

import requests
from runtime_limits import setting


def key_pool(primary, extra):
    return list(dict.fromkeys(value.strip() for value in [primary or '', *(extra or '').replace('\n', ',').split(',')]
                              if value.strip()))


class FallbackTransport:
    def __init__(self, key, model, timeout):
        self.key, self.model, self.timeout = key, model, timeout
        groq_model = os.getenv('GROQ_MODEL', 'openai/gpt-oss-120b')
        fallback_model = os.getenv('GEMINI_FALLBACK_MODEL', model)
        self.slots = [dict(provider='gemini', model=model if value == key else fallback_model, key=value, slot=index + 1,
                           disabled=False, ready_at=0)
                      for index, value in enumerate(key_pool(key, os.getenv('GEMINI_API_KEYS')))]
        self.slots += [dict(provider='groq', model=groq_model, key=value, slot=index + 1,
                            disabled=False, ready_at=0)
                       for index, value in enumerate(key_pool(os.getenv('GROQ_API_KEY'), os.getenv('GROQ_API_KEYS')))]
        self.events = []
        self.read_cap=setting('LLM_READ_CAP_SECONDS',3,0.1,60,float)
        self.request_count = 0
        self.request_budget = None
        self.request_interval = setting('LLM_REQUEST_INTERVAL_SECONDS',0,0,60,float)
        self.max_output_tokens = setting('LLM_MAX_OUTPUT_TOKENS',4096,128,8192)
        self.last_request = 0
        self.wait_seconds = 0.0
        self.lock = RLock()
        self.call_deadline=setting('LLM_CALL_DEADLINE_SECONDS',20,0.01,120,float)
        self.lock_timeout=setting('LLM_LOCK_TIMEOUT_SECONDS',1,0.001,10,float)
        self.max_attempts=setting('LLM_MAX_ATTEMPTS',6,1,20)
        self.max_response_bytes=setting('LLM_MAX_RESPONSE_BYTES',262144,1024,1048576)
        self.event_limit=setting('LLM_EVENT_RETENTION',200,1,2000)

    def _event(self, event, slot, *, cooldown=0, disable=False):
        with self.lock:
            if disable:
                slot['disabled'] = True
            if cooldown:
                slot['ready_at'] = max(slot['ready_at'], time.monotonic() + cooldown)
            from observability import provider
            provider(event)
            self.events.append(event)
            del self.events[:-self.event_limit]

    def _reserve_attempt(self, slot, deadline):
        # Protect cooldown, budget, and pacing only. Provider I/O must not
        # hold this lock or unrelated requests queue behind a slow provider.
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None, 'LLM call deadline exceeded.'
            if not self.lock.acquire(timeout=min(self.lock_timeout, remaining)):
                return None, 'LLM service is busy; retry later.'
            try:
                now = time.monotonic()
                if now >= deadline:
                    return None, 'LLM call deadline exceeded.'
                if slot['disabled'] or slot['ready_at'] > now:
                    return None, None
                attempt_deadline = deadline
                if slot['provider'] == 'gemini' and any(
                    candidate['provider'] == 'groq' and not candidate['disabled']
                    and candidate['ready_at'] <= now for candidate in self.slots
                ):
                    # Share one cutoff across the Gemini keys so an available
                    # fallback has time left in the same call budget.
                    attempt_deadline -= min(5.0, self.call_deadline / 2)
                    if attempt_deadline <= now:
                        return None, None
                if self.request_budget is not None and self.request_count >= self.request_budget:
                    return None, 'Evaluation model-call budget exhausted.'
                delay = self.request_interval - (now - self.last_request)
                if delay <= 0:
                    self.last_request = now
                    self.request_count += 1
                    return attempt_deadline, None
                if delay >= attempt_deadline - now:
                    if attempt_deadline < deadline:
                        return None, None
                    return None, 'LLM call deadline exceeded before request pacing.'
                self.wait_seconds += delay
            finally:
                self.lock.release()
            time.sleep(delay)

    def _call(self, prompt):
        if not isinstance(prompt,str) or len(prompt)>65536:
            return None,'LLM prompt exceeds the configured size limit.'
        deadline = time.monotonic() + self.call_deadline
        if not self.slots:
            return None, 'No Gemini or Groq credentials are configured.'
        attempted = False
        attempts=0
        skip_slow_primary = False
        for slot in self.slots:
            if skip_slow_primary and slot['provider']=='gemini':
                continue
            remaining=deadline-time.monotonic()
            if remaining<=0: return None,'LLM call deadline exceeded.'
            if attempts>=self.max_attempts: return None,'LLM attempt limit exhausted.'
            attempt_deadline, error = self._reserve_attempt(slot, deadline)
            if error:
                return None, error
            if attempt_deadline is None:
                continue
            attempted = True
            attempts+=1
            provider = slot['provider']
            event = {k: slot[k] for k in ['provider', 'model', 'slot']}
            event.update(success=False, status_code=None, total_tokens=0)
            response=None
            cooldown = 0
            attempt_started=time.monotonic()
            try:
                if provider == 'gemini':
                    url = f"https://generativelanguage.googleapis.com/v1beta/{slot['model']}:generateContent"
                    headers = {'x-goog-api-key': slot['key']}
                    body = {'contents': [{'parts': [{'text': prompt}]}],
                            'generationConfig': {'temperature': 0, 'maxOutputTokens': self.max_output_tokens}}
                else:
                    url = 'https://api.groq.com/openai/v1/chat/completions'
                    headers = {'Authorization': 'Bearer ' + slot['key']}
                    body = {'model': slot['model'], 'messages': [{'role': 'user', 'content': prompt}],
                            'temperature': 0, 'max_completion_tokens': self.max_output_tokens}
                if prompt.startswith('Analytics JSON. Goal '):
                    if provider == 'gemini':
                        body['generationConfig']['responseMimeType'] = 'application/json'
                    else:
                        body['response_format'] = {'type': 'json_object'}
                remaining=attempt_deadline-time.monotonic()
                if remaining<=0: raise requests.Timeout()
                connect_timeout = min(2, remaining / 4)
                read_timeout = min(self.timeout, self.read_cap, remaining - connect_timeout)
                response = requests.post(url, headers=headers, json=body, timeout=(connect_timeout,read_timeout), allow_redirects=False,stream=True)
                event['status_code'] = response.status_code
                if response.status_code != 200:
                    event['error_type'] = 'http_error'
                    disable = response.status_code in {400, 401, 403, 404}
                    if not disable:
                        try:
                            retry = float(response.headers.get('retry-after', '60'))
                        except (ValueError, TypeError):
                            retry = 60
                        if not math.isfinite(retry): retry=60
                        cooldown = min(300, max(1, retry))
                    event['seconds']=round(time.monotonic()-attempt_started,6)
                    self._event(event, slot, cooldown=cooldown, disable=disable)
                    continue
                content=bytearray()
                # One-byte chunks allow a monotonic deadline check during slow
                # bodies. Socket/DNS operations are still not OS-preempted.
                for chunk in response.iter_content(chunk_size=1):
                    if time.monotonic()>=attempt_deadline: raise requests.Timeout()
                    content.extend(chunk)
                    if len(content)>self.max_response_bytes: raise ValueError('Response size limit')
                payload=json.loads(content)
                if provider == 'gemini':
                    parts = payload.get('candidates', [{}])[0].get('content', {}).get('parts', [])
                    text = ''.join(part.get('text', '') for part in parts if not part.get('thought'))
                    event['total_tokens'] = int(payload.get('usageMetadata', {}).get('totalTokenCount', 0))
                else:
                    text = payload.get('choices', [{}])[0].get('message', {}).get('content', '')
                    event['total_tokens'] = int(payload.get('usage', {}).get('total_tokens', 0))
                if text and isinstance(text,str) and len(text)<=32768 and time.monotonic()<attempt_deadline:
                    event['success'] = True
                    event['seconds']=round(time.monotonic()-attempt_started,6)
                    self._event(event, slot)
                    return text, None
                event['error_type'] = 'empty_response'
                cooldown = 30
            except (requests.RequestException, ValueError, TypeError, IndexError, AttributeError,KeyError) as exc:
                # Never include exception text: provider errors can contain secrets.
                if isinstance(exc,requests.ReadTimeout) and provider=='gemini':
                    with self.lock:
                        skip_slow_primary=any(x['provider']=='groq' and not x['disabled'] and x['ready_at']<=time.monotonic() for x in self.slots)
                event['error_type'] = type(exc).__name__
                cooldown = 30
            finally:
                if response is not None: response.close()
            event['seconds']=round(time.monotonic()-attempt_started,6)
            self._event(event, slot, cooldown=cooldown)
        if time.monotonic()>=deadline:
            return None,'LLM call deadline exceeded.'
        if not attempted:
            return None, 'All LLM credentials are disabled or cooling down.'
        return None, 'All available Gemini/Groq attempts failed; inspect redacted provider events.'
