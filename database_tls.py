"""Explicit SQL TLS policy; strict by default, development exception opt-in."""
import atexit
import logging
import os
from pathlib import Path
import re
import ssl
import tempfile


def configure_database_tls():
    trust=os.getenv('DB_TRUST_SERVER_CERTIFICATE','false').lower()
    if trust not in {'true','false'}:
        raise ValueError('DB_TRUST_SERVER_CERTIFICATE must be true or false.')
    insecure=trust=='true'
    if insecure and os.getenv('APP_ENV','production').lower()!='development':
        raise ValueError('Untrusted database certificates are allowed only with APP_ENV=development.')
    ca=os.getenv('DB_CA_FILE','').strip()
    hostname=os.getenv('DB_CERTIFICATE_HOSTNAME','').strip()
    if insecure and (ca or hostname):
        raise ValueError('Choose certificate verification or the explicit development exception, not both.')
    if hostname and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9.-]{0,252}',hostname):
        raise ValueError('Invalid expected database certificate hostname.')
    default=Path(__file__).resolve().parent/'security'/'freetds.conf'
    if not insecure and not ca and not hostname:
        return str(default),False
    lines=['[global]','    tds version = 7.4','    encryption = require','    read-only intent = yes']
    if insecure:
        lines+=['    ca file =','    check certificate hostname = no']
        logging.getLogger(__name__).warning('Development database TLS exception: encryption is required, but server certificate verification is disabled. API access is restricted to loopback.')
    else:
        if ca:
            path=Path(ca).expanduser().resolve()
            if any(char in str(path) for char in '\r\n\x00') or not path.is_file():
                raise ValueError('DB_CA_FILE must name an existing trusted PEM certificate file.')
            try: ssl.create_default_context(cafile=str(path))
            except (ssl.SSLError,OSError):
                raise ValueError('DB_CA_FILE is not a readable PEM CA/certificate file.') from None
            ca=str(path).replace('\\','/')
        lines+=['    ca file = '+(ca or 'system'),'    check certificate hostname = yes']
        if hostname: lines+=['    certificate hostname = '+hostname]
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',prefix='insightbot-tls-',suffix='.conf',delete=False) as output:
        output.write('\n'.join(lines)+'\n')
        generated=Path(output.name)
    atexit.register(generated.unlink,missing_ok=True)
    return str(generated),insecure
