import pytest

from deploy.share_demo import parse_args, session_auth


@pytest.mark.parametrize("flags,protection_enabled", [([], True), (["--no-auth"], False)])
def test_sharing_auth_options(tmp_path, flags, protection_enabled):
    session = tmp_path / "session"
    _, args = parse_args(["bundle", str(session), *flags])
    options = session_auth(args.session_dir, no_auth=args.no_auth, reuse_session=args.reuse_session)

    assert ("auth" in options) is protection_enabled
    assert ("auth_message" in options) is protection_enabled
    assert (session / "password").exists() is protection_enabled
    if protection_enabled:
        assert options["auth"][0] == "professor"
    else:
        assert session_auth(session, no_auth=True, reuse_session=True) == {}
