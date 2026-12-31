import os
from types import ModuleType

from .errors import ClipFarmerError

SERVICE_NAME = "clipfarmer"
DEFAULT_PROVIDER_ACCOUNT = "default-provider"
MODEL_ACCOUNT_PREFIX = "analysis-model:"
TRANSCRIPTION_PROVIDER_ACCOUNT = "transcription-provider"
TRANSCRIPTION_MODEL_ACCOUNT_PREFIX = "transcription-model:"
TRANSCRIPTION_KEY_ACCOUNT_PREFIX = "transcription-key:"
PROVIDERS = ("openai", "anthropic")
TRANSCRIPTION_PROVIDERS = ("openai", "groq", "gemini", "local")
DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-haiku-4-5-20251001",
}
DEFAULT_TRANSCRIPTION_MODELS = {
    "openai": "whisper-1",
    "groq": "whisper-large-v3-turbo",
    "gemini": "gemini-3.5-transcribe",
    "local": "small",
}


def configure_api_key(provider: str, api_key: str, model: str) -> None:
    if provider not in PROVIDERS:
        raise ClipFarmerError(f"Unsupported AI provider: {provider}")
    cleaned_key = api_key.strip()
    if not cleaned_key:
        raise ClipFarmerError("The API key cannot be empty.")
    cleaned_model = model.strip()
    if not cleaned_model:
        raise ClipFarmerError("The analysis model cannot be empty.")

    keyring, keyring_error = _load_keyring()
    try:
        keyring.set_password(SERVICE_NAME, provider, cleaned_key)
        keyring.set_password(SERVICE_NAME, f"{MODEL_ACCOUNT_PREFIX}{provider}", cleaned_model)
        keyring.set_password(SERVICE_NAME, DEFAULT_PROVIDER_ACCOUNT, provider)
    except keyring_error as exc:
        raise ClipFarmerError(
            "Could not save credentials to the system keychain. Check that your OS credential store is unlocked."
        ) from exc


def get_api_key(provider: str) -> str | None:
    if provider not in PROVIDERS:
        raise ClipFarmerError(f"Unsupported AI provider: {provider}")

    environment_key = os.environ.get(f"{provider.upper()}_API_KEY", "").strip()
    if environment_key:
        return environment_key

    keyring, keyring_error = _load_keyring()
    try:
        return keyring.get_password(SERVICE_NAME, provider)
    except keyring_error as exc:
        raise ClipFarmerError(
            "Could not read credentials from the system keychain. Check that your OS credential store is unlocked."
        ) from exc


def get_default_provider() -> str | None:
    keyring, keyring_error = _load_keyring()
    try:
        provider = keyring.get_password(SERVICE_NAME, DEFAULT_PROVIDER_ACCOUNT)
    except keyring_error as exc:
        raise ClipFarmerError(
            "Could not read the saved provider from the system keychain."
        ) from exc

    if provider is None:
        return None
    if provider not in PROVIDERS:
        raise ClipFarmerError("The saved provider setting is invalid. Run `clipfarmer setup` again.")
    return provider


def set_default_provider(provider: str) -> None:
    if provider not in PROVIDERS:
        raise ClipFarmerError(f"Unsupported AI provider: {provider}")
    keyring, keyring_error = _load_keyring()
    try:
        keyring.set_password(SERVICE_NAME, DEFAULT_PROVIDER_ACCOUNT, provider)
    except keyring_error as exc:
        raise ClipFarmerError(
            "Could not save the selected provider in the system keychain."
        ) from exc


def set_analysis_model(provider: str, model: str) -> None:
    if provider not in PROVIDERS:
        raise ClipFarmerError(f"Unsupported AI provider: {provider}")
    cleaned_model = model.strip()
    if not cleaned_model:
        raise ClipFarmerError("The analysis model cannot be empty.")
    keyring, keyring_error = _load_keyring()
    try:
        keyring.set_password(SERVICE_NAME, f"{MODEL_ACCOUNT_PREFIX}{provider}", cleaned_model)
    except keyring_error as exc:
        raise ClipFarmerError(
            "Could not save the analysis model in the system keychain."
        ) from exc


def get_analysis_model(provider: str) -> str:
    if provider not in PROVIDERS:
        raise ClipFarmerError(f"Unsupported AI provider: {provider}")

    try:
        keyring, keyring_error = _load_keyring()
    except ClipFarmerError:
        if os.environ.get(f"{provider.upper()}_API_KEY", "").strip():
            return DEFAULT_MODELS[provider]
        raise

    try:
        model = keyring.get_password(SERVICE_NAME, f"{MODEL_ACCOUNT_PREFIX}{provider}")
    except keyring_error as exc:
        raise ClipFarmerError(
            "Could not read the saved analysis model from the system keychain."
        ) from exc
    return model or DEFAULT_MODELS[provider]


def configure_transcription_api_key(provider: str, api_key: str) -> None:
    if provider not in TRANSCRIPTION_PROVIDERS or provider == "local":
        raise ClipFarmerError(f"Unsupported transcription API provider: {provider}")
    cleaned_key = api_key.strip()
    if not cleaned_key:
        raise ClipFarmerError("The transcription API key cannot be empty.")

    account = _transcription_key_account(provider)
    keyring, keyring_error = _load_keyring()
    try:
        keyring.set_password(SERVICE_NAME, account, cleaned_key)
    except keyring_error as exc:
        raise ClipFarmerError(
            "Could not save transcription credentials to the system keychain. "
            "Check that your OS credential store is unlocked."
        ) from exc


def get_transcription_api_key(provider: str) -> str | None:
    if provider not in TRANSCRIPTION_PROVIDERS:
        raise ClipFarmerError(f"Unsupported transcription provider: {provider}")
    if provider == "local":
        return None
    if provider == "openai":
        return get_api_key("openai")

    environment_names = {
        "groq": ("GROQ_API_KEY",),
        "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    }
    for name in environment_names[provider]:
        value = os.environ.get(name, "").strip()
        if value:
            return value

    keyring, keyring_error = _load_keyring()
    try:
        return keyring.get_password(SERVICE_NAME, _transcription_key_account(provider))
    except keyring_error as exc:
        raise ClipFarmerError(
            "Could not read transcription credentials from the system keychain. "
            "Check that your OS credential store is unlocked."
        ) from exc


def get_default_transcription_provider() -> str:
    keyring, keyring_error = _load_keyring()
    try:
        provider = keyring.get_password(SERVICE_NAME, TRANSCRIPTION_PROVIDER_ACCOUNT)
    except keyring_error as exc:
        raise ClipFarmerError(
            "Could not read the saved transcription provider from the system keychain."
        ) from exc

    if provider is not None:
        if provider not in TRANSCRIPTION_PROVIDERS:
            raise ClipFarmerError(
                "The saved transcription provider is invalid. Run `clipfarmer config transcription`."
            )
        return provider

    for candidate in TRANSCRIPTION_PROVIDERS:
        if candidate != "local" and get_transcription_api_key(candidate):
            return candidate
    return "local"


def set_default_transcription_provider(provider: str) -> None:
    if provider not in TRANSCRIPTION_PROVIDERS:
        raise ClipFarmerError(f"Unsupported transcription provider: {provider}")
    keyring, keyring_error = _load_keyring()
    try:
        keyring.set_password(SERVICE_NAME, TRANSCRIPTION_PROVIDER_ACCOUNT, provider)
    except keyring_error as exc:
        raise ClipFarmerError(
            "Could not save the selected transcription provider in the system keychain."
        ) from exc


def get_transcription_model(provider: str) -> str:
    if provider not in TRANSCRIPTION_PROVIDERS:
        raise ClipFarmerError(f"Unsupported transcription provider: {provider}")
    if provider == "local":
        return DEFAULT_TRANSCRIPTION_MODELS[provider]

    try:
        keyring, keyring_error = _load_keyring()
    except ClipFarmerError:
        if get_transcription_api_key(provider):
            return DEFAULT_TRANSCRIPTION_MODELS[provider]
        raise
    try:
        model = keyring.get_password(
            SERVICE_NAME,
            f"{TRANSCRIPTION_MODEL_ACCOUNT_PREFIX}{provider}",
        )
    except keyring_error as exc:
        raise ClipFarmerError(
            "Could not read the transcription model from the system keychain."
        ) from exc
    return model or DEFAULT_TRANSCRIPTION_MODELS[provider]


def set_transcription_model(provider: str, model: str) -> None:
    if provider not in TRANSCRIPTION_PROVIDERS or provider == "local":
        raise ClipFarmerError(f"Unsupported transcription model provider: {provider}")
    cleaned_model = model.strip()
    if not cleaned_model:
        raise ClipFarmerError("The transcription model cannot be empty.")
    keyring, keyring_error = _load_keyring()
    try:
        keyring.set_password(
            SERVICE_NAME,
            f"{TRANSCRIPTION_MODEL_ACCOUNT_PREFIX}{provider}",
            cleaned_model,
        )
    except keyring_error as exc:
        raise ClipFarmerError(
            "Could not save the transcription model in the system keychain."
        ) from exc


def _transcription_key_account(provider: str) -> str:
    if provider == "openai":
        return "openai"
    return f"{TRANSCRIPTION_KEY_ACCOUNT_PREFIX}{provider}"


def _load_keyring() -> tuple[ModuleType, type[Exception]]:
    try:
        import keyring
        from keyring.errors import KeyringError
    except ImportError as exc:
        raise ClipFarmerError(
            "Secure credential storage is unavailable. Reinstall ClipFarmer with its dependencies."
        ) from exc

    try:
        backend = keyring.get_keyring()
        if getattr(backend, "priority", 0) <= 0:
            raise ClipFarmerError(
                "No system credential-store backend is available. Unlock/configure your OS keychain and retry."
            )
    except KeyringError as exc:
        raise ClipFarmerError(
            "Could not access the system credential store. Unlock/configure your OS keychain and retry."
        ) from exc
    return keyring, KeyringError


DEVICES = ("cpu", "nvidia", "amd", "auto")


def get_device() -> str:
    try:
        keyring, error = _load_keyring()
    except ClipFarmerError:
        return "auto"  # Allow environment-only API credentials without a keychain.
    try:
        device = keyring.get_password(SERVICE_NAME, "device")
    except error as exc:
        raise ClipFarmerError("Could not read the saved device.") from exc
    return device if device in DEVICES else "auto"


def set_device(device: str) -> None:
    if device not in DEVICES:
        raise ClipFarmerError(f"Unsupported device: {device}")
    keyring, error = _load_keyring()
    try:
        keyring.set_password(SERVICE_NAME, "device", device)
    except error as exc:
        raise ClipFarmerError("Could not save the selected device.") from exc
