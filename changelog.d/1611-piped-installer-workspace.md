### Fixes

- **Fixed (`scripts/install.sh`): running the piped installer inside an unrelated Cargo project now installs the requested hipfire version (#1472).** The installer took that project for a hipfire checkout and ignored `--branch` and `--tag`. Running the script from a real checkout still uses that checkout.
