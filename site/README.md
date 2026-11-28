# Handbook site

The build reads numbered Markdown chapters from `docs/`, diagrams from `docs/assets/`, and Jupyter notebooks from `notebooks/`. A notebook with the same filename stem as a chapter appears in that chapter’s navigation. All notebooks are listed on the home page.

Run the following commands from the repository root to build and preview the site.

```sh
npm ci --prefix site
npm run build --prefix site
python3 -m http.server 8080 --directory site/dist
```

Open http://localhost:8080/. Notebook previews render saved cells and supported outputs. Download the original notebook to execute it in Jupyter.

In the GitHub repository, set **Settings → Pages → Source** to **GitHub Actions**. The `Publish handbook` workflow builds pull requests and deploys pushes to `main`. The generated site uses relative links and works at the repository’s GitHub Pages path.
