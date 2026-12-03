# TODO — docs (ฟีฟ่า) · PM + submission package

**Criteria:** Part 2, Submission Package (5%), plus overall completeness.
**Deadline:** Sun 6 Dec 2026 23:59. **Submitted on MyCourseVille on 4 Dec 2026, 00:19.**

## Submission package

- [x] **Architecture diagram**: `architecture.png` (full, from `architecture.md`); flow version on slide 6
- [x] **Slides (PDF)**: `slides.pdf`, 19 slides, built from `slides/slides.html`
      (`python "docs (ฟีฟ่า)/slides/make_figs.py"`, `make_assets.py`, then `node "docs (ฟีฟ่า)/slides/build_pdf.mjs"`)
- [x] Speaking scripts: talking points `slides/script.md`, voice-over `slides/vo_script.md` (single presenter)
- [x] **Video, 14:51**, YouTube unlisted: https://youtu.be/2LC4xQts3Xg — data and every scraped source (slides 3–5),
      each component with the diagram and results (6–14), dashboard demo + time-lapse clip (15). Recorded per slide
      with `recorder/server.py`, dashboard demo filmed with `recorder/record_dashboard.mjs`, built with
      `recorder/make_video.py`
- [x] **Google Drive folder**, anyone with the link can view:
      https://drive.google.com/drive/folders/1PqnHKBxhaa-sw1vaXVnsiyxEb67wzlDr (video, slides PDF, code zip, README)
- [x] Submitted on MyCourseVille (Drive link + YouTube link); every link checked from a signed-out session
- [ ] Post in Discord `#project-showroom` with a short project description and the YouTube link (by 6 Dec 23:59)

## Left open

- Dashboard not deployed (needs a repository admin on Streamlit Community Cloud); slides 15 and 19 show no URL.
- `.github/CODEOWNERS` still has placeholders; the team worked through hand-offs rather than per-folder PR review.
