# MemLife project page

Static, self-contained project page for *MemLife: Curating and Reasoning over Long-Term Egocentric Video Memories*.
It uses no external fonts, scripts, or trackers, so it can be served from any static host.

```
index.html            page content
static/css/style.css  styles
static/js/main.js     accuracy/recall toggle and BibTeX copy button
static/images/        figures rendered from the paper PDFs and example frames
.nojekyll             tells GitHub Pages to serve the files as they are
```

To preview locally, open `index.html` in a browser, or run `python3 -m http.server` in this folder.

To deploy with GitHub Pages, put these files in a `gh-pages` branch or a `docs/` folder of the repository and enable Pages in the repository settings.
For `facebookresearch/MemLife`, the page is then served at https://facebookresearch.github.io/MemLife/.
