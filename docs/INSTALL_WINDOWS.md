# Install KaggleFleet on Windows (WSL 2)

KaggleFleet's supported Windows workflow is **Ubuntu on Windows Subsystem for Linux 2 (WSL 2)**. Run the `kfleet` CLI and Dashboard inside the Ubuntu terminal. Native PowerShell/CMD installation is not currently the documented or CI-tested Windows environment.

This guide targets Windows 11 or Windows 10 version 2004 (build 19041) or newer. Hardware virtualization must be available and enabled.

## 1. Install WSL 2 and Ubuntu

Open **PowerShell as Administrator** and run:

```powershell
wsl --install -d Ubuntu-24.04
```

Restart Windows if prompted. Open **Ubuntu 24.04** from the Start menu. On first launch, create a Linux username and password. This Linux account is separate from your Windows account; the password will not appear as you type it.

If WSL is already installed, list available distributions and install Ubuntu if needed:

```powershell
wsl --list --online
wsl --install -d Ubuntu-24.04
wsl --update
wsl --status
wsl --list --verbose
```

Confirm that the Ubuntu distribution uses WSL 2. If it shows version `1`, run the following in PowerShell:

```powershell
wsl --set-version Ubuntu-24.04 2
```

## 2. Install Linux prerequisites

Run the remaining commands in the **Ubuntu (WSL) terminal**, not in PowerShell:

```bash
sudo apt update
sudo apt upgrade -y
sudo apt install -y git python3 python3-venv python3-pip pipx
pipx ensurepath
```

Close and reopen the Ubuntu terminal so the updated `PATH` takes effect. Verify the tools:

```bash
python3 --version
git --version
pipx --version
```

Use a Python version supported by the project (Python 3.9 or newer). Ubuntu 24.04's system Python meets this requirement.

## 3. Install KaggleFleet

After the `v0.6.0` GitHub Release and tag are published, install the pinned release with:

```bash
pipx install "git+https://github.com/totiendat5101103024/KaggleFleet.git@v0.6.0"
kfleet --version
```

The version command should report `kfleet 0.6.0`. To update a pipx installation to a later release, use:

```bash
pipx upgrade kaggle-fleet
```

If the `kfleet` command is not found, reopen Ubuntu and run `pipx ensurepath` again. Check the installation with `pipx list`.

## 4. Configure your Kaggle account

In Ubuntu, run:

```bash
kfleet account login --label "My Kaggle account"
kfleet account list
```

Complete the authentication flow shown by the CLI. Keep Kaggle credentials inside your WSL Linux home directory. Never commit credential files to Git or paste API tokens into an issue, pull request, log, or chat.

If you already use a Kaggle API credential file, keep it in the Linux user's Kaggle configuration directory with restrictive permissions. Do not store it in the repository.

## 5. Prepare notebooks and start the Dashboard

Keep the working directory in the WSL Linux filesystem:

```bash
mkdir -p ~/kagglefleet/notebooks
cd ~/kagglefleet
kfleet notebook list --notebooks-dir ~/kagglefleet/notebooks
```

Copy or create `.ipynb` files under `~/kagglefleet/notebooks`. Start the Dashboard from Ubuntu:

```bash
kfleet serve
```

Open the Dashboard in your Windows browser at:

```text
http://127.0.0.1:8080/
```

Keep the Ubuntu terminal open while the foreground service is running. Press `Ctrl+C` in that terminal to stop it. For background or automatic startup, follow the Linux service deployment guide; do not install a separate Windows service for the WSL process.

## 6. Work with files and an editor

To open the current WSL directory in Windows File Explorer, run this from Ubuntu:

```bash
explorer.exe .
```

You can also browse the WSL distribution in Explorer using `\\wsl$\Ubuntu-24.04\home\<linux-user>\`.

For the best performance, keep Git repositories, Python environments, notebooks, and generated outputs in the WSL filesystem (for example, `/home/<linux-user>/...`). Avoid placing an active project under `/mnt/c/...` when running Linux tools against it; cross-filesystem access can be slower.

For Visual Studio Code, install VS Code on Windows, add Microsoft's **WSL** extension, open the Ubuntu project directory, then run `code .` from that directory in Ubuntu.

## 7. GPU execution notes

KaggleFleet submits notebooks to Kaggle. Selecting a Kaggle GPU means the notebook executes on Kaggle's remote infrastructure; a local NVIDIA GPU or CUDA installation inside WSL is not required for remote Kaggle runs. A local GPU is only relevant if you separately run workloads inside WSL.

## Troubleshooting

### WSL commands are unavailable

Run PowerShell as Administrator and use `wsl --install`. Supported one-command installation requires Windows 10 version 2004 (build 19041) or newer, or Windows 11. Older Windows versions need Microsoft's manual WSL installation procedure.

### WSL or Ubuntu is not responding

From PowerShell:

```powershell
wsl --update
wsl --shutdown
wsl --list --verbose
```

Then launch Ubuntu again from the Start menu.

### `kfleet` is not found

In Ubuntu:

```bash
pipx ensurepath
pipx list
```

Close and reopen the Ubuntu terminal, then retry `kfleet --version`.

### Dashboard does not open in Windows

Confirm that `kfleet serve` is still running in Ubuntu and that it reports the local Dashboard address. Open `http://127.0.0.1:8080/` in the Windows browser. Check the port setting and local firewall policy if the address is unavailable.

## Official references

- [Microsoft: Install WSL](https://learn.microsoft.com/windows/wsl/install)
- [Microsoft: Set up a WSL development environment](https://learn.microsoft.com/windows/wsl/setup/environment)
- [Microsoft: Work across Windows and Linux filesystems](https://learn.microsoft.com/windows/wsl/filesystems)
- [pipx: Install pipx](https://pipx.pypa.io/stable/how-to/install-pipx.html)
