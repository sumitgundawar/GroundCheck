# Public demo on a Hugging Face Space

`Dockerfile.space` builds the lean image for the try-it page (`PUBLIC_DEMO=1`): no torchvision,
DICOM, document parsing or database drivers, and the search index is built at image build time.
The page, the two demo endpoints and the rate limit are in `app/public_demo.py`; every other path
answers 404 in this mode.

Hugging Face builds the file named `Dockerfile`, so the Space branch carries this one under that name:

```sh
git switch -c space-demo
git mv -f Dockerfile.space Dockerfile
git commit -m "Space: lean public demo image"
git push origin space-demo:main
git switch - && git branch -D space-demo
```

Run it locally:

```sh
PUBLIC_DEMO=1 uvicorn app.main:app --port 7861
```

Settings: `DEMO_RATE_PER_MINUTE` (default 10) and `DEMO_RATE_PER_HOUR` (default 120) per client address,
held in memory only.
