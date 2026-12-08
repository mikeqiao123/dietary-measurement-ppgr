# Repository publication and updates

Public repository: https://github.com/mikeqiao123/dietary-measurement-ppgr

The owner created the empty public repository and granted write access. The public source tree is published through the GitHub connector. Author data are not uploaded. The historical preparation-only messages in the original downloadable rc1 archive describe its state before publication.

For subsequent updates, clone the public repository, make changes, verify and commit:

```bash
git clone https://github.com/mikeqiao123/dietary-measurement-ppgr.git
cd dietary-measurement-ppgr
python -m pip install -r requirements.txt
python scripts/verify_repository.py
python scripts/aggregate_report.py
```

When deliberately changing release files, update the release hash manifest before running verification. Preserve the existing history and scientific protocol distinctions. Do not upload the sibling author reproducibility bundle. No blanket open-source or source-data licence has been granted by this release candidate; final licence and citation details remain for author approval.

Granular figure-source data and related figures/manuscript files are withheld after automatic review. Do not add them through another encoding, archive or representation to bypass that restriction.
