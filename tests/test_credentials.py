from contextlib import redirect_stdout
from io import StringIO
import os
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from clipfarmer.credentials import (
    DEFAULT_MODELS,
    DEFAULT_TRANSCRIPTION_MODELS,
    configure_api_key,
    configure_transcription_api_key,
    get_analysis_model,
    get_api_key,
    get_default_provider,
    get_default_transcription_provider,
    get_transcription_api_key,
    get_transcription_model,
    set_default_transcription_provider,
    set_transcription_model,
)
from clipfarmer.cli import main
from clipfarmer.errors import ClipFarmerError


def fake_keyring_modules() -> tuple[ModuleType, ModuleType, dict[tuple[str, str], str]]:
    values: dict[tuple[str, str], str] = {}
    keyring = ModuleType("keyring")
    keyring.get_keyring = lambda: SimpleNamespace(priority=1)  # type: ignore[attr-defined]
    keyring.set_password = lambda service, account, secret: values.__setitem__(  # type: ignore[attr-defined]
        (service, account), secret
    )
    keyring.get_password = lambda service, account: values.get((service, account))  # type: ignore[attr-defined]
    errors = ModuleType("keyring.errors")
    errors.KeyringError = RuntimeError  # type: ignore[attr-defined]
    return keyring, errors, values


class CredentialTests(unittest.TestCase):
    def test_setup_saves_key_and_default_provider(self) -> None:
        keyring, errors, values = fake_keyring_modules()
        with patch.dict(sys.modules, {"keyring": keyring, "keyring.errors": errors}):
            with patch.dict(os.environ, {"OPENAI_API_KEY": ""}):
                configure_api_key("openai", "  secret-token  ", "gpt-custom")
                self.assertEqual(get_api_key("openai"), "secret-token")
                self.assertEqual(get_default_provider(), "openai")
                self.assertEqual(get_analysis_model("openai"), "gpt-custom")

        self.assertEqual(values[("clipfarmer", "openai")], "secret-token")
        self.assertEqual(values[("clipfarmer", "analysis-model:openai")], "gpt-custom")

    def test_environment_key_overrides_saved_key_without_keyring_access(self) -> None:
        with patch.dict(os.environ, {"OPENAI_API_KEY": "environment-token"}):
            self.assertEqual(get_api_key("openai"), "environment-token")

    def test_transcription_settings_and_key_are_saved_separately(self) -> None:
        keyring, errors, values = fake_keyring_modules()
        with (
            patch.dict(sys.modules, {"keyring": keyring, "keyring.errors": errors}),
            patch.dict(os.environ, {"GROQ_API_KEY": ""}),
        ):
            configure_transcription_api_key("groq", " groq-secret ")
            set_transcription_model("groq", "whisper-large-v3")
            set_default_transcription_provider("groq")

            self.assertEqual(get_transcription_api_key("groq"), "groq-secret")
            self.assertEqual(get_transcription_model("groq"), "whisper-large-v3")
            self.assertEqual(get_default_transcription_provider(), "groq")
            self.assertIsNone(get_api_key("anthropic"))

        self.assertEqual(
            values[("clipfarmer", "transcription-key:groq")],
            "groq-secret",
        )
        self.assertEqual(
            values[("clipfarmer", "transcription-model:groq")],
            "whisper-large-v3",
        )

    def test_default_transcription_model_is_gemini_transcribe(self) -> None:
        keyring, errors, _ = fake_keyring_modules()
        with patch.dict(sys.modules, {"keyring": keyring, "keyring.errors": errors}):
            self.assertEqual(
                get_transcription_model("gemini"),
                DEFAULT_TRANSCRIPTION_MODELS["gemini"],
            )

    def test_setup_command_saves_entered_model_without_echoing_key(self) -> None:
        keyring, errors, values = fake_keyring_modules()
        output = StringIO()
        with (
            patch.dict(sys.modules, {"keyring": keyring, "keyring.errors": errors}),
            patch("sys.argv", ["clipfarmer", "setup"]),
            patch("clipfarmer.cli.getpass.getpass", return_value="secret-token"),
            patch("builtins.input", side_effect=["gpt-custom", "", "", "2"]),
            patch("clipfarmer.hardware.select_encoder"),
            redirect_stdout(output),
        ):
            main()

        self.assertEqual(values[("clipfarmer", "device")], "nvidia")
        self.assertIn("Saved OpenAI credentials", output.getvalue())
        self.assertNotIn("secret-token", output.getvalue())
        self.assertEqual(values[("clipfarmer", "analysis-model:openai")], "gpt-custom")
        self.assertEqual(
            values[("clipfarmer", "transcription-model:openai")],
            DEFAULT_TRANSCRIPTION_MODELS["openai"],
        )

    def test_setup_command_uses_default_model_when_prompt_is_empty(self) -> None:
        keyring, errors, values = fake_keyring_modules()
        output = StringIO()
        with (
            patch.dict(sys.modules, {"keyring": keyring, "keyring.errors": errors}),
            patch("sys.argv", ["clipfarmer", "setup"]),
            patch("clipfarmer.cli.getpass.getpass", return_value="secret-token"),
            patch("builtins.input", side_effect=["", "", "", ""]),
            redirect_stdout(output),
        ):
            main()

        self.assertIn("Saved OpenAI credentials", output.getvalue())
        self.assertNotIn("secret-token", output.getvalue())
        self.assertEqual(values[("clipfarmer", "analysis-model:openai")], DEFAULT_MODELS["openai"])

    def test_config_menu_lists_actions_and_shows_current_config(self) -> None:
        keyring, errors, _ = fake_keyring_modules()
        output = StringIO()
        with (
            patch.dict(sys.modules, {"keyring": keyring, "keyring.errors": errors}),
            patch("sys.argv", ["clipfarmer", "config"]),
            patch("builtins.input", return_value="1"),
            redirect_stdout(output),
        ):
            configure_api_key("openai", "secret-token", "gpt-custom")
            main()

        self.assertIn("1. Info", output.getvalue())
        self.assertIn("2. Model", output.getvalue())
        self.assertIn("3. Provider", output.getvalue())
        self.assertIn("4. Transcription", output.getvalue())
        self.assertIn("Provider: OpenAI", output.getvalue())
        self.assertIn("Analysis model: gpt-custom", output.getvalue())
        self.assertIn("API key: configured", output.getvalue())
        self.assertIn("Transcription provider: OpenAI Whisper", output.getvalue())
        self.assertNotIn("secret-token", output.getvalue())

    def test_config_model_menu_saves_selected_model(self) -> None:
        keyring, errors, values = fake_keyring_modules()
        output = StringIO()
        with patch.dict(sys.modules, {"keyring": keyring, "keyring.errors": errors}):
            configure_api_key("openai", "secret-token", DEFAULT_MODELS["openai"])
            with (
                patch("sys.argv", ["clipfarmer", "config", "model"]),
                patch("builtins.input", return_value="2"),
                redirect_stdout(output),
            ):
                main()

        self.assertEqual(values[("clipfarmer", "analysis-model:openai")], "gpt-4o")

    def test_config_provider_menu_saves_selected_provider(self) -> None:
        keyring, errors, values = fake_keyring_modules()
        output = StringIO()
        with patch.dict(sys.modules, {"keyring": keyring, "keyring.errors": errors}):
            configure_api_key("openai", "openai-secret", DEFAULT_MODELS["openai"])
            with (
                patch("sys.argv", ["clipfarmer", "config", "provider"]),
                patch("builtins.input", side_effect=["2", ""]),
                patch("clipfarmer.cli.getpass.getpass", return_value="anthropic-secret"),
                redirect_stdout(output),
            ):
                main()

        self.assertEqual(values[("clipfarmer", "default-provider")], "anthropic")
        self.assertEqual(values[("clipfarmer", "anthropic")], "anthropic-secret")
        self.assertEqual(
            values[("clipfarmer", "analysis-model:anthropic")],
            DEFAULT_MODELS["anthropic"],
        )

    def test_config_transcription_menu_saves_groq_and_model(self) -> None:
        keyring, errors, values = fake_keyring_modules()
        output = StringIO()
        with patch.dict(sys.modules, {"keyring": keyring, "keyring.errors": errors}):
            configure_api_key("openai", "openai-secret", DEFAULT_MODELS["openai"])
            with (
                patch("sys.argv", ["clipfarmer", "config", "transcription"]),
                patch("builtins.input", side_effect=["2", "1"]),
                patch("clipfarmer.cli.getpass.getpass", return_value="groq-secret"),
                redirect_stdout(output),
            ):
                main()

        self.assertEqual(values[("clipfarmer", "transcription-provider")], "groq")
        self.assertEqual(values[("clipfarmer", "transcription-key:groq")], "groq-secret")
        self.assertEqual(
            values[("clipfarmer", "transcription-model:groq")],
            "whisper-large-v3-turbo",
        )
        self.assertIn("Transcription set to Groq Whisper API", output.getvalue())

    def test_rejects_empty_key(self) -> None:
        with self.assertRaisesRegex(ClipFarmerError, "cannot be empty"):
            configure_api_key("openai", "  ", "gpt-custom")

    def test_rejects_empty_model(self) -> None:
        with self.assertRaisesRegex(ClipFarmerError, "model cannot be empty"):
            configure_api_key("openai", "secret-token", "  ")


if __name__ == "__main__":
    unittest.main()
