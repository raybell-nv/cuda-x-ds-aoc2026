# cuda-x-ds-aoc2026

HTML pages and experiments for CUDA-X data science Advent of Code 2026.

## Share HTML with GitHub Pages

Site: https://raybell-nv.github.io/cuda-x-ds-aoc2026/

1. Add your HTML file and any assets to `docs/`, for example `docs/day-01.html`.
2. Commit and push to `main`.
3. After the Pages deployment finishes, share
   `https://raybell-nv.github.io/cuda-x-ds-aoc2026/day-01.html`.

For a shorter URL, use `docs/day-01/index.html` and share
`https://raybell-nv.github.io/cuda-x-ds-aoc2026/day-01/`.
Add links to `docs/index.html` to list pages on the homepage.

Use relative asset links, such as `./assets/chart.png`, so they work under the
repository's URL prefix. Commit any scripts, stylesheets, images, and data that
the page needs. Pages serves static files; Python and other server-side code must
run elsewhere or produce HTML ahead of time.

GitHub Pages publishes `docs/` on `main`, with Jekyll processing disabled by
`docs/.nojekyll`. Check deployments in the repository's **Actions** tab and
configuration under **Settings → Pages**.

Published files may be publicly accessible even though this repository is
private. Only place content intended for sharing in `docs/`.
