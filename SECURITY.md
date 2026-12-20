# Security policy

KaggleFleet stores Kaggle credentials for several people on one machine, so security reports are
taken seriously.

## Reporting a vulnerability

Please **do not open a public issue**. Use GitHub's
[private vulnerability reporting](https://github.com/totiendat5101103024/KaggleFleet/security/advisories/new)
and include steps to reproduce. We aim to respond within a week.

## Threat model

**In scope:**

- Credentials of one account being used for, or leaking into, another account's commands.
- Other websites open in your browser driving the local web panel (CSRF, DNS rebinding).
- Secrets reaching the browser, logs, `--json` output, or error messages.
- Files written with permissions that are too broad.

**Out of scope:**

- An attacker who already runs code as your OS user. Credentials are stored unencrypted in
  `~/.kaggle_fleet` (mode `0700` / `0600`), the same way the Kaggle CLI stores its own.
- Exposing `kfleet serve` on a network address. The panel has no authentication, which is documented.
  Use an SSH tunnel instead.

**Account bundles** (`kfleet account export --include-secrets`) contain every exported account's
credentials. They are encrypted with `openssl enc -aes-256-cbc -pbkdf2` (600,000 PBKDF2-SHA256 rounds)
and authenticated with an HMAC-SHA256 whose key is derived separately from the passphrase; the HMAC is
checked before decryption. The passphrase is passed to `openssl` over an inherited pipe (`-pass fd:N`),
never in argv or the environment of the child, and the plaintext never touches disk. Creating a bundle is
CLI-only. The web panel, `/api/*` and the MCP server never export or restore credentials. A bundle is
only as strong as its passphrase: use a long one, and delete the file once it has been restored.

**The MCP server** (`kfleet mcp`) exposes run, queue and report tools only. It cannot sign in, add,
remove or switch accounts, change notification or watchdog settings, or start servers. `stop_run`
deletes a kernel on Kaggle and requires `confirm: true`.

## Hardening tips

- Keep `kfleet serve` on `127.0.0.1` (the default).
- Run KaggleFleet on a machine whose users you trust.
- Remove accounts you no longer use with `kfleet account remove`, and revoke their API tokens on kaggle.com.
