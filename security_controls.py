"""Fail-closed boundaries for the analytics service (no generated-code sandbox)."""
import hashlib
import hmac
import json
import math
import os
import re


def database_permission_checks_required():
    value=os.getenv('DB_ENFORCE_LEAST_PRIVILEGE','true').lower()
    if value not in {'true','false'}:
        raise ValueError('DB_ENFORCE_LEAST_PRIVILEGE must be true or false.')
    if value=='false' and os.getenv('APP_ENV','production').lower()!='development':
        raise ValueError('Existing privileged database logins are allowed only with APP_ENV=development.')
    return value=='true'


def parse_model_json(text):
    """Reject duplicate keys, nonfinite numbers, excessive size/depth and prose."""
    if not isinstance(text,str) or len(text)>32768:
        raise ValueError('Invalid model JSON size/type.')
    def unique(pairs):
        result={}
        for key,value in pairs:
            if key in result: raise ValueError('Duplicate JSON field.')
            result[key]=value
        return result
    def invalid_constant(value):
        raise ValueError('Nonfinite JSON constant.')
    result=json.loads(text,object_pairs_hook=unique,parse_constant=invalid_constant)
    stack=[(result,0)]; count=0
    while stack:
        item,depth=stack.pop(); count+=1
        if depth>16 or count>2048: raise ValueError('Model JSON is too complex.')
        if isinstance(item,dict): stack.extend((v,depth+1) for v in item.values())
        elif isinstance(item,list): stack.extend((v,depth+1) for v in item)
        elif isinstance(item,float) and not math.isfinite(item): raise ValueError('Nonfinite JSON number.')
    return result


def credentials():
    """A separate bearer credential per user; no anonymous/local bypass."""
    try:
        users = json.loads(os.getenv('INSIGHTBOT_AUTH_TOKENS', '{}'))
        if not isinstance(users, dict) or not users:
            return {}
        tokens = []
        for name, user in users.items():
            if not isinstance(name, str) or not name or not isinstance(user, dict):
                return {}
            token = user.get('token')
            if not isinstance(token, str) or len(token) < 32 or not token.isascii():
                return {}
            if user.get('role') not in {'analyst', 'admin'} or token in tokens:
                return {}
            tokens.append(token)
        return users
    except (ValueError, TypeError):
        return {}


def authenticate(header):
    users = credentials()
    if not users:
        return None, 503
    if not isinstance(header, str) or not header.startswith('Bearer '):
        return None, 401
    supplied = header[7:].encode('utf-8')
    identity = None
    for name, user in users.items():
        if hmac.compare_digest(supplied, user['token'].encode('ascii')):
            identity = {'id': name, 'role': user['role'],
                        'credential_id': hashlib.sha256(supplied).hexdigest()}
    return (identity, 200) if identity else (None, 401)


def redact(value):
    secrets = [v for k, v in os.environ.items()
               if v and any(word in k.upper() for word in ('PASSWORD', 'API_KEY', 'SECRET', 'TOKEN'))]
    secrets += [u['token'] for u in credentials().values()]
    for key in ('GEMINI_API_KEYS', 'GROQ_API_KEYS'):
        secrets += [v.strip() for v in os.getenv(key, '').replace('\n', ',').split(',') if v.strip()]

    def clean(item):
        if isinstance(item, str):
            for secret in sorted(set(secrets), key=len, reverse=True):
                item = item.replace(secret, '[REDACTED]')
            return item
        if isinstance(item, dict):
            return {clean(str(k)): clean(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [clean(v) for v in item]
        return item
    return clean(value)


IDENTIFIER = r'(?:[A-Za-z_][A-Za-z0-9_]*|\[[A-Za-z_][A-Za-z0-9_ ]*\])'
PROJECTION = rf'(?:\*|{IDENTIFIER}|(?:COUNT|SUM|AVG|MIN|MAX)\(\s*(?:\*|{IDENTIFIER})\s*\))'
READ_QUERY = re.compile(
    rf'SELECT\s+(?:TOP\s+([1-9][0-9]{{0,4}})\s+)?'
    rf'{PROJECTION}(?:\s*,\s*{PROJECTION})*\s+FROM\s+'
    r'(?:dbo|\[dbo\])\.(?:AnalyticsRecords|\[AnalyticsRecords\])', re.IGNORECASE)


def validate_read_query(query):
    if not isinstance(query, str) or not query.strip() or len(query) > 4000:
        return False, 'SQL must be a nonempty string of at most 4000 characters.'
    match = READ_QUERY.fullmatch(query.strip())
    if not match or (match.group(1) and int(match.group(1)) > 10000):
        return False, 'Unsafe SQL: only approved projections from dbo.AnalyticsRecords are allowed.'
    return True, None


def verify_database_permissions(conn):
    """Inspect effective rights, including inherited rights, before reading data.

    This intentionally rejects db_owner/db_datareader and unknown rights. A DBA
    must provision a dedicated account with SELECT on the approved object only.
    """
    cursor = conn.cursor()
    try:
        for target, allowed in [('SERVER', {'CONNECT SQL', 'VIEW ANY DATABASE'}),
                                ('DATABASE', {'CONNECT'})]:
            cursor.execute(f"SELECT permission_name FROM sys.fn_my_permissions(NULL, '{target}')")
            actual = {row[0].upper() for row in cursor.fetchall()}
            if not actual or actual - allowed:
                raise PermissionError('Database account does not satisfy the least-privilege policy.')
        cursor.execute("SELECT permission_name FROM sys.fn_my_permissions('dbo.AnalyticsRecords', 'OBJECT')")
        actual = {row[0].upper() for row in cursor.fetchall()}
        if 'SELECT' not in actual or actual - {'SELECT'}:
            raise PermissionError('Approved dataset must have SELECT permission only.')
        # Reject effective rights to all other visible user objects, including
        # EXECUTE on procedures and column-level permissions on other tables.
        cursor.execute("""SELECT p.permission_name FROM sys.objects AS o
            CROSS APPLY sys.fn_my_permissions(
                QUOTENAME(SCHEMA_NAME(o.schema_id)) + '.' + QUOTENAME(o.name), 'OBJECT') AS p
            WHERE o.is_ms_shipped = 0 AND o.object_id <> OBJECT_ID('dbo.AnalyticsRecords')""")
        if cursor.fetchall():
            raise PermissionError('Database account has access outside the approved dataset.')
        cursor.execute("""SELECT permission_name FROM sys.database_permissions
            WHERE state = 'W' AND grantee_principal_id IN
                (SELECT principal_id FROM sys.user_token)""")
        if cursor.fetchall():
            raise PermissionError('Database account must not be able to delegate permissions.')
    finally:
        cursor.close()
