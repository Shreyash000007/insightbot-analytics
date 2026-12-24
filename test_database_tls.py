"""SQL certificate policy defaults, explicit development exception and scope."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import certifi
import data_analysis_ollama as app
from database_tls import configure_database_tls
from test_security import AUTH_ENV,USERS
from security_controls import database_permission_checks_required


class DatabaseTLSTests(unittest.TestCase):
    def setUp(self):
        env=patch.dict(os.environ,{'APP_ENV':'production','DB_TRUST_SERVER_CERTIFICATE':'false','DB_CA_FILE':'','DB_CERTIFICATE_HOSTNAME':''})
        env.start(); self.addCleanup(env.stop)

    def test_default_requires_trusted_certificate_and_hostname(self):
        path,insecure=configure_database_tls()
        self.assertFalse(insecure)
        config=Path(path).read_text()
        self.assertIn('encryption = require',config)
        self.assertIn('ca file = system',config)
        self.assertIn('check certificate hostname = yes',config)

    def test_untrusted_certificate_exception_is_rejected_in_production(self):
        with patch.dict(os.environ,{'DB_TRUST_SERVER_CERTIFICATE':'true'}),self.assertRaises(ValueError):
            configure_database_tls()

    def test_explicit_development_exception_still_requires_encryption(self):
        with patch.dict(os.environ,{'APP_ENV':'development','DB_TRUST_SERVER_CERTIFICATE':'true'}):
            path,insecure=configure_database_tls()
        config=Path(path).read_text()
        self.assertTrue(insecure)
        self.assertIn('encryption = require',config)
        self.assertIn('ca file =\n',config)
        self.assertIn('check certificate hostname = no',config)

    def test_custom_ca_bundle_keeps_verification(self):
        with patch.dict(os.environ,{'DB_CA_FILE':certifi.where(),'DB_CERTIFICATE_HOSTNAME':'sql.example.test'}):
            path,insecure=configure_database_tls()
        self.assertFalse(insecure)
        config=Path(path).read_text()
        self.assertIn('check certificate hostname = yes',config)
        self.assertIn('certificate hostname = sql.example.test',config)

    def test_invalid_or_conflicting_tls_configuration_is_rejected(self):
        for settings in [{'DB_TRUST_SERVER_CERTIFICATE':'maybe'}, {'DB_CA_FILE':'missing-ca-file.pem'},
                         {'DB_CERTIFICATE_HOSTNAME':'bad\ncheck certificate hostname = no'},
                         {'APP_ENV':'development','DB_TRUST_SERVER_CERTIFICATE':'true','DB_CA_FILE':certifi.where()}]:
            with self.subTest(settings=settings),patch.dict(os.environ,settings),self.assertRaises(ValueError):
                configure_database_tls()

    def test_development_api_is_restricted_to_loopback(self):
        with patch.dict(os.environ,AUTH_ENV),patch.object(app,'DEVELOPMENT_DB_TLS',True):
            client=app.app.test_client()
            headers={'Authorization':'Bearer '+USERS['alice']['token']}
            self.assertEqual(client.get('/status',headers=headers).status_code,200)
            response=client.get('/status',headers=headers,environ_overrides={'REMOTE_ADDR':'198.51.100.42'})
            self.assertEqual(response.status_code,403)
            self.assertIn('loopback',response.json['error'])

    def test_privileged_login_exception_requires_explicit_development_mode(self):
        with patch.dict(os.environ,{'DB_ENFORCE_LEAST_PRIVILEGE':'true'}):
            self.assertTrue(database_permission_checks_required())
        with patch.dict(os.environ,{'DB_ENFORCE_LEAST_PRIVILEGE':'false'}),self.assertRaises(ValueError):
            database_permission_checks_required()
        with patch.dict(os.environ,{'APP_ENV':'development','DB_ENFORCE_LEAST_PRIVILEGE':'false'}):
            self.assertFalse(database_permission_checks_required())

    def test_existing_login_works_only_with_the_development_exception(self):
        from unittest.mock import Mock
        import pandas as pd
        conn=Mock()
        with patch.multiple(app,DB_SERVER='test-server',DB_NAME='test-database',DB_USER='test-user',DB_PASSWORD='test-password',ENFORCE_DATABASE_PERMISSIONS=False),patch.object(app.pymssql,'connect',return_value=conn),patch.object(app,'verify_database_permissions') as verify,patch.object(app,'read_sql_bounded',return_value=pd.DataFrame({'Amount':[1]})):
            frame,error=app.connect_and_fetch_data()
        self.assertIsNone(error)
        self.assertEqual(len(frame),1)
        verify.assert_not_called()
        conn.close.assert_called_once()


if __name__=='__main__': unittest.main()
