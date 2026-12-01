# TODO — docs (ฟีฟ่า) · PM + submission package

**Criteria:** Part 2, Submission Package (5%), plus overall completeness.
**Deadline:** submit on MyCourseVille by **Sun 6 Dec 2026** (late submissions lose points).

## Team setup

- [ ] Fill GitHub usernames in `.github/CODEOWNERS`; invite teammates to the private repo
- [ ] Each member works on a branch and opens a PR

## Timeline

| Date | Milestone |
|---|---|
| Sun 29 Nov | scraping data delivered (เพา) |
| Tue 1 Dec | pipeline end-to-end + scraped data joined (เก้อ), weights published (พัท) |
| Thu 3 Dec | analysis figures (พัท), dashboard deployed (เต้), insights + slides drafts (ม่อน) |
| Fri 4 – Sat 5 Dec | record + edit the video, final slides |
| Sun 6 Dec | submit + post on Discord |

## Submission package

- [x] **Architecture diagram**: `architecture.png` (full, from `architecture.md`); flow version on slide 6
- [x] **Slides (PDF) — draft**: `slides.pdf`, 19 slides, built from `slides/slides.html`
      (`python "docs (ฟีฟ่า)/slides/make_figs.py"`, `make_assets.py`, then `node "docs (ฟีฟ่า)/slides/build_pdf.mjs"`)
- [x] Speaking script with speakers and timing (15:00): `slides/script.md`
- [ ] Slides: team review; add the dashboard URL after deploy (slides 15, 19)
- [ ] **Video, 15 min**, YouTube unlisted or public: (1) data used, including every scraped source;
      (2) each required component, with the diagram and the analysis results; (3) demo of interesting results
      (dashboard + clip). Presentation quality is graded.
- [ ] **Google Drive folder**, sharing set to "anyone with the link: viewer": source code (or repo link), slides PDF,
      video link
- [ ] Submit on MyCourseVille; check that every link opens in an incognito window (unopenable links score 0)
- [ ] Post in Discord `#project-showroom` with a short project description
