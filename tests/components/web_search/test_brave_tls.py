"""The Brave client follows ``server.network.ssl``: a custom CA file or
directory is trusted and ``verify_ssl: false`` turns verification off.

The client used to ignore all three: it took the CA only from
``SSL_CERT_FILE``/``SSL_CERT_DIR``, which the scraper service sets after
aiohttp built its default context, and never read ``verify_ssl``.

Each test serves HTTPS on 127.0.0.1 with a certificate signed by a CA made
for the test.
"""

import datetime
import ipaddress
import ssl
import subprocess
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import pytest
from aiohttp import web
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from private_gpt.components.web.web_search.providers.brave import (
    BraveSearchProvider,
)


def _write_ca_and_server_cert(folder: Path) -> tuple[Path, Path, Path]:
    now = datetime.datetime.now(datetime.UTC)
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "test CA")])
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=1))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(ca_key, hashes.SHA256())
    )
    server_key = ec.generate_private_key(ec.SECP256R1())
    server_cert = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")]))
        .issuer_name(ca_name)
        .public_key(server_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=1))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .add_extension(
            x509.SubjectAlternativeName(
                [x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
            ),
            critical=False,
        )
        .sign(ca_key, hashes.SHA256())
    )
    ca_file = folder / "ca.pem"
    cert_file = folder / "server.pem"
    key_file = folder / "server.key"
    ca_file.write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))
    cert_file.write_bytes(server_cert.public_bytes(serialization.Encoding.PEM))
    key_file.write_bytes(
        server_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return ca_file, cert_file, key_file


@pytest.fixture
async def https_server(tmp_path: Path) -> AsyncIterator[tuple[str, Path]]:
    """An HTTPS server on 127.0.0.1; yields its URL and its CA file."""
    ca_file, cert_file, key_file = _write_ca_and_server_cert(tmp_path)
    server_context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    server_context.load_cert_chain(cert_file, key_file)

    app = web.Application()
    app.router.add_get("/", lambda request: web.json_response({"ok": True}))
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0, ssl_context=server_context)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    try:
        yield f"https://127.0.0.1:{port}/", ca_file
    finally:
        await runner.cleanup()


def _provider(
    cert_file: str | None = None, cert_dir: str | None = None, verify_ssl: bool = True
) -> BraveSearchProvider:
    network = SimpleNamespace(
        proxy=SimpleNamespace(enabled=False),
        ssl=SimpleNamespace(
            cert_file=cert_file, cert_dir=cert_dir, verify_ssl=verify_ssl
        ),
    )
    settings = SimpleNamespace(
        brave=SimpleNamespace(api_key="key", rate_limit=1.0, timeout=30),
        server=SimpleNamespace(network=network),
    )
    return BraveSearchProvider(settings)  # type: ignore[arg-type]


async def _status(provider: BraveSearchProvider, url: str) -> int:
    session = await provider._ensure_session()
    try:
        async with session.get(url) as response:
            return response.status
    finally:
        await session.close()


async def test_custom_ca_file_is_trusted(https_server: tuple[str, Path]) -> None:
    url, ca_file = https_server
    assert await _status(_provider(cert_file=str(ca_file)), url) == 200


async def test_custom_ca_dir_is_trusted(
    https_server: tuple[str, Path], tmp_path: Path
) -> None:
    url, ca_file = https_server
    ca_dir = tmp_path / "cas"
    ca_dir.mkdir()
    # OpenSSL looks a CA up in a directory by its subject hash.
    hash_name = subprocess.run(
        ["openssl", "x509", "-hash", "-noout", "-in", str(ca_file)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    (ca_dir / f"{hash_name}.0").write_bytes(ca_file.read_bytes())

    assert await _status(_provider(cert_dir=str(ca_dir)), url) == 200


async def test_verify_ssl_false_skips_verification(
    https_server: tuple[str, Path],
) -> None:
    url, _ = https_server
    assert await _status(_provider(verify_ssl=False), url) == 200


async def test_unknown_ca_is_still_refused(https_server: tuple[str, Path]) -> None:
    url, _ = https_server
    with pytest.raises(aiohttp.ClientConnectorCertificateError):
        await _status(_provider(), url)
