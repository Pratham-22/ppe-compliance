#!/usr/bin/env bash
# Upload RF-DETR checkpoint as a GitHub Release asset.
# Run from the ppe-compliance repo root after `git push` works.
#
# Usage:
#   export GH_TOKEN=ghp_xxxxxxxx   # PAT with `repo` scope
#   bash scripts/upload_release_weights.sh
#
# Or install GitHub CLI and run:
#   gh auth login
#   bash scripts/upload_release_weights.sh

set -euo pipefail

REPO="Pratham-22/ppe-compliance"
TAG="v0.1"
TITLE="v0.1 — RF-DETR checkpoint"
NOTES="Fine-tuned RF-DETR Large checkpoint (epoch 44) for PPE video inference."
WEIGHT="outputs/rfdetr_large/checkpoint_epoch44.pth"

if [[ ! -f "$WEIGHT" ]]; then
  echo "Missing weight file: $WEIGHT" >&2
  exit 1
fi

if ! command -v gh >/dev/null 2>&1; then
  echo "GitHub CLI (gh) not found."
  echo "Install: https://cli.github.com/  OR set GH_TOKEN and use the curl fallback below."
  echo
  echo "Curl fallback (needs GH_TOKEN):"
  cat <<'EOF'
# 1) Create release
RESP=$(curl -sS -X POST \
  -H "Authorization: Bearer $GH_TOKEN" \
  -H "Accept: application/vnd.github+json" \
  https://api.github.com/repos/Pratham-22/ppe-compliance/releases \
  -d '{"tag_name":"v0.1","name":"v0.1 — RF-DETR checkpoint","body":"Fine-tuned RF-DETR Large checkpoint (epoch 44)."}')
UPLOAD_URL=$(echo "$RESP" | python3 -c 'import sys,json; print(json.load(sys.stdin)["upload_url"].split("{")[0])')
# 2) Upload asset (~258 MB)
curl -sS -X POST \
  -H "Authorization: Bearer $GH_TOKEN" \
  -H "Accept: application/vnd.github+json" \
  -H "Content-Type: application/octet-stream" \
  --data-binary @"outputs/rfdetr_large/checkpoint_epoch44.pth" \
  "${UPLOAD_URL}?name=checkpoint_epoch44.pth"
EOF
  exit 1
fi

if gh release view "$TAG" --repo "$REPO" >/dev/null 2>&1; then
  echo "Release $TAG exists — uploading asset (overwrite if present)..."
  gh release upload "$TAG" "$WEIGHT" --repo "$REPO" --clobber
else
  echo "Creating release $TAG and uploading $WEIGHT ..."
  gh release create "$TAG" "$WEIGHT" \
    --repo "$REPO" \
    --title "$TITLE" \
    --notes "$NOTES"
fi

echo "Done: https://github.com/$REPO/releases/tag/$TAG"
