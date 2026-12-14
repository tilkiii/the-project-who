"""1.5.4: offline chat answers a Turkish message in Turkish and invents no persona statement."""

import shutil
from pathlib import Path

import pytest

from who.config import settings
from who.engine.twin_chat import TwinChat

DEMO_SRC = Path(__file__).resolve().parent.parent / "profiles" / "target_x"


@pytest.fixture
def target_x():
    if not DEMO_SRC.exists():
        pytest.skip("bundled Target X demo profile not present")
    shutil.copytree(DEMO_SRC, Path(settings.profiles_dir) / "target_x")
    return settings.get_target_dirs("Target X", create=False)


def test_turkish_greeting_gets_turkish_offline_reply(target_x):
    reply = TwinChat("Target X", target_x).respond("Selam nasılsın?")
    assert "Merhaba" in reply or "çevrimdışı" in reply.lower()
    assert "Hello. I am" not in reply
    assert "analytical clarity" not in reply
