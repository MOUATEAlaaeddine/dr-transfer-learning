"""Start a share link (optional password) from the staged RetinaLens bundle."""

import argparse
from inspect import signature
from ipaddress import IPv4Address
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("session_dir", type=Path, help="Private directory for the tunnel and uploads")
    parser.add_argument("--reuse-session", action="store_true",
                        help="Restart a previously created private sharing session")
    parser.add_argument("--no-auth", action="store_true",
                        help="Allow anyone with the link to use the demo without signing in")
    parser.add_argument("--local-only", action="store_true",
                        help="Run the app locally for a separately configured Gradio tunnel")
    parser.add_argument("--port", type=int, default=7861, help="Local loopback port")
    parser.add_argument("--frpc-client", type=Path, help="Verified Gradio relay client for a scoped DNS fallback")
    parser.add_argument("--relay-ip", type=IPv4Address, help="IPv4 from DNS for Gradio's official TLS relay")
    args = parser.parse_args(argv)
    if bool(args.frpc_client) != bool(args.relay_ip) or (args.local_only and args.frpc_client):
        parser.error("Supply --frpc-client and --relay-ip together for a Gradio share.")
    if args.frpc_client:
        args.frpc_client = args.frpc_client.resolve()
    return parser, args


def session_auth(session, *, no_auth, reuse_session):
    if reuse_session:
        if session.stat().st_mode & 0o077:
            raise ValueError("The session directory must be private.")
    else:
        session.mkdir(mode=0o700, parents=True, exist_ok=False)
    if no_auth:
        return {}

    password_path = session / "password"
    if reuse_session:
        if password_path.stat().st_mode & 0o077:
            raise ValueError("The password file must be private.")
        password = password_path.read_text(encoding="utf-8").strip()
    else:
        password = secrets.token_urlsafe(18)
        with open(password_path, "x", opener=private_file) as stream:
            stream.write(password + "\n")
    return {
        "auth": ("professor", password),
        "auth_message": "RetinaLens class demo. Use an authorized, de-identified fundus photo.",
    }


def main():
    parser, args = parse_args()
    bundle = args.bundle.resolve()
    if not (bundle / "Dockerfile").is_file() or not (bundle / "configs/fundus_gate.json").is_file():
        parser.error("Stage the demo before sharing it.")
    if (bundle / "data").exists():
        parser.error("Share the staged demo directory, which excludes the project dataset.")
    session = args.session_dir.resolve()
    try:
        auth = session_auth(session, no_auth=args.no_auth, reuse_session=args.reuse_session)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.no_auth:
        print("Public demo: anyone with the link can use it while this Mac is running it.", flush=True)
    os.environ["HF_HOME"] = str(session / "hf")
    os.environ["GRADIO_TEMP_DIR"] = str(session / "uploads")
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.chdir(bundle)
    sys.path.insert(0, str(bundle))

    from app.app import build_app

    demo = build_app(share_banner=not args.local_only, hide_api=args.no_auth).queue(
        max_size=8, api_open=False if args.no_auth else None
    )
    launch_parameters = signature(demo.launch).parameters
    footer = {}
    if "footer_links" in launch_parameters:
        footer["footer_links"] = []
    elif "show_api" in launch_parameters:
        footer["show_api"] = False
    demo.launch(
        share=not (args.local_only or args.frpc_client), server_name="127.0.0.1", server_port=args.port,
        enable_monitoring=False, max_file_size="10mb",
        blocked_paths=[str(bundle / name) for name in (".git", "app", "configs", "outputs", "results", "src", "data")],
        prevent_thread_lock=bool(args.frpc_client),
        **footer,
        **auth,
    )
    if args.frpc_client:
        run_relay(args.frpc_client, args.relay_ip, args.port, session)


def run_relay(client, relay_ip, port, session):
    import hashlib
    import httpx
    from gradio.networking import GRADIO_API_SERVER
    from gradio.tunneling import BINARY_URL, CHECKSUMS

    with client.open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != CHECKSUMS.get(BINARY_URL):
        raise ValueError("Tunnel client does not match the official Gradio checksum.")

    response = httpx.get(GRADIO_API_SERVER, timeout=15)
    response.raise_for_status()
    relay = response.json()[0]
    if relay["host"] != "gradio-live.com":
        raise ValueError("Unexpected Gradio relay hostname.")
    certificate = session / "relay-ca.pem"
    certificate.write_text(relay["root_ca"], encoding="utf-8")
    config = session / "relay.ini"
    config.write_text(
        f"[common]\nserver_addr = {relay_ip}\nserver_port = {int(relay['port'])}\n"
        f"tls_enable = true\ntls_server_name = {relay['host']}\ntls_trusted_ca_file = {certificate}\n"
        f"\n[{secrets.token_hex(9)}]\ntype = http\nlocal_ip = 127.0.0.1\nlocal_port = {port}\n"
        "subdomain = random\nuse_encryption = true\nuse_compression = true\n",
        encoding="utf-8",
    )
    with subprocess.Popen([str(client), "-c", str(config)]) as process:
        try:
            while process.poll() is None:
                time.sleep(1)
        finally:
            if process.poll() is None:
                process.terminate()
        if process.returncode:
            raise RuntimeError(f"Gradio relay exited with code {process.returncode}")


def private_file(path, flags):
    return os.open(path, flags, 0o600)


if __name__ == "__main__":
    main()
