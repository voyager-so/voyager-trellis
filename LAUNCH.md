# Launch day

Run these steps only after Ravi approves the release and the private demo Space smoke test passes. The full sequence is in [TRELLIS.2-Turbo launch plan §5b](https://github.com/Nullframe/vomotion/blob/main/docs/turbo/launch-plan.md#5b-launch-day-in-this-order-everything-goes-live-within-one-hour).

## 1. Prepare the approved 0.1.0 source

From a fresh working directory, clone both release repositories. Build the CLI wheel and source distribution in a fresh output directory and check both before opening the launch window.

```bash
gh repo clone voyager-so/voyager-trellis
gh repo clone voyager-so/comfyui-voyager-trellis

TRELLIS_DIST="$(mktemp -d)"
uv build --no-sources --out-dir "$TRELLIS_DIST" voyager-trellis
uvx twine check --strict "$TRELLIS_DIST"/*
(
  cd comfyui-voyager-trellis &&
  uvx --from comfy-cli comfy --skip-prompt --no-enable-telemetry node validate
)
```

Comfy validation currently succeeds with six `E702` warnings in the vendored exporter. If a newer CLI treats those warnings as errors, split the flagged statements onto separate lines and rerun validation before publishing.

## 2. Make GitHub and Hugging Face public

Review the Hugging Face branches and remove any that are excluded from the release before making the model public. Run these commands once at launch, with GitHub admin access and the Hugging Face org token available through Doppler.

```bash
gh repo edit voyager-so/voyager-trellis --visibility public --accept-visibility-change-consequences
gh repo edit voyager-so/comfyui-voyager-trellis --visibility public --accept-visibility-change-consequences

doppler run -p studio -c local_personal -- uv run --no-project --with huggingface_hub python -c '
from huggingface_hub import HfApi
api = HfApi()
api.update_repo_settings("voyager-so/TRELLIS.2-Turbo", private=False)
api.update_repo_settings("voyager-so/TRELLIS.2-Turbo", repo_type="space", private=False)
'
```

## 3. Publish the Python CLI to PyPI

Use an account-scoped PyPI token for the first release and enter it at the hidden Twine prompt. Run the upload in the same shell as the build.

```bash
uvx twine upload --repository pypi --username __token__ "$TRELLIS_DIST"/*
```

## 4. Publish the node pack to the Comfy Registry

Use a registry API key for publisher `voyager`. The pack ID is `comfyui-voyager-trellis`.

```bash
(
  cd comfyui-voyager-trellis &&
  doppler run -p studio -c local_personal -- sh -c 'uvx --from comfy-cli comfy --skip-prompt --no-enable-telemetry node publish --token "${COMFY_REGISTRY_API_KEY:?Set COMFY_REGISTRY_API_KEY in Doppler}"'
)
```

The required metadata is present. The optional `Icon` is blank, and the optional banner and compatibility classifiers are absent. If adding an icon, use a publicly reachable square image up to 400 × 400 px. [Comfy Registry metadata specification](https://docs.comfy.org/registry/specifications)

## 5. Smoke test the public installs

From a clean Python environment and a ComfyUI installation, check the new listings and installs. Verify `voyager-trellis info` reports `voyager-so/TRELLIS.2-Turbo` with `is_fallback: false` without a Hugging Face token.

```bash
python -m pip install 'voyager-trellis==0.1.0'
voyager-trellis info
comfy node install comfyui-voyager-trellis
```
