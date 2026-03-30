import json

import pytest
from botocore.exceptions import ClientError

from latest_ai_development.secrets_manager import SecretsManager


class FakeSecretsClient:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.secret_ids = []

    def get_secret_value(self, SecretId):
        self.secret_ids.append(SecretId)
        if self.error:
            raise self.error
        return self.response


class FakeSession:
    def __init__(self, client):
        self._client = client
        self.calls = []

    def client(self, service_name, region_name):
        self.calls.append((service_name, region_name))
        return self._client


def test_secrets_manager_uses_default_region(monkeypatch: pytest.MonkeyPatch):
    fake_client = FakeSecretsClient(response={"SecretString": "value"})
    fake_session = FakeSession(fake_client)
    monkeypatch.delenv("AWS_REGION", raising=False)
    monkeypatch.setattr("boto3.session.Session", lambda: fake_session)

    manager = SecretsManager()

    assert fake_session.calls == [("secretsmanager", "us-east-1")]
    assert manager.client is fake_client


def test_get_secret_returns_raw_secret_string(monkeypatch: pytest.MonkeyPatch):
    fake_client = FakeSecretsClient(response={"SecretString": "raw-secret"})
    monkeypatch.setenv("AWS_REGION", "ap-south-1")
    monkeypatch.setattr("boto3.session.Session", lambda: FakeSession(fake_client))

    manager = SecretsManager()

    assert manager.get_secret("my-secret") == "raw-secret"
    assert fake_client.secret_ids == ["my-secret"]


def test_get_secret_returns_key_from_json_secret(monkeypatch: pytest.MonkeyPatch):
    fake_client = FakeSecretsClient(
        response={"SecretString": json.dumps({"api_key": "abc123", "other": "value"})}
    )
    monkeypatch.setattr("boto3.session.Session", lambda: FakeSession(fake_client))

    manager = SecretsManager()

    assert manager.get_secret("json-secret", "api_key") == "abc123"


def test_get_secret_reraises_client_error(monkeypatch: pytest.MonkeyPatch):
    error = ClientError(
        error_response={"Error": {"Code": "ResourceNotFoundException", "Message": "missing"}},
        operation_name="GetSecretValue",
    )
    fake_client = FakeSecretsClient(error=error)
    monkeypatch.setattr("boto3.session.Session", lambda: FakeSession(fake_client))

    manager = SecretsManager()

    with pytest.raises(ClientError):
        manager.get_secret("missing-secret")
