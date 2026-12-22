# Team guide: working on Google Colab and committing to GitHub

Repository: https://github.com/ycnpy6/Ecommerce-conversion (public)

This guide is for Manel, Rania and Houssam. Follow it once from top to bottom (about 15 minutes),
then use the "Daily routine" section every time you work.

---

## 0. The rules (read first)

**Who owns what.** You only create or edit your own files. Everything else belongs to someone else.

| Person | Files | Branch |
|---|---|---|
| Yacine | `data/`, `src/config.py`, `src/preprocessing.py`, `notebooks/00_colab_setup_check.ipynb`, `notebooks/01_preprocessing_eda.ipynb`, `tests/`, `results/`, `requirements*.txt`, `README.md`, `docs/` | `main` |
| Manel | `notebooks/02_regression.ipynb`, `src/linear_regression_numpy.py` | `manel` |
| Rania | `notebooks/03_classification.ipynb`, `src/feature_engineering.py` | `rania` |
| Houssam | `notebooks/04_clustering_pca.ipynb`, `src/pca_utils.py` | `houssam` |

**Never:**
- edit someone else's file. If you think a shared file (`src/config.py`, `src/preprocessing.py`) has a bug, tell Yacine;
- recompute the train/test split or change `data/`. Always load data with `get_data()`;
- commit a scaled or encoded CSV, a GitHub token or a password, or a large file (the whole project must stay well under 20 MB);
- push directly to `main`. Work on your branch and open a pull request.

**Always:** make every modelling choice with cross-validation on the training set. Use the test set only once,
at the very end, for your final reported score.

---

## 1. One-time setup (each teammate)

### 1.1 Get write access to the repository
1. Create a GitHub account if you do not have one, and send your **GitHub username** to Yacine.
2. Yacine adds you: repository **Settings > Collaborators > Add people**.
3. You receive an e-mail invitation. Click **Accept invitation** (or open
   https://github.com/ycnpy6/Ecommerce-conversion/invitations). Without this step you cannot save anything.

### 1.2 Create your branch
A branch is your personal copy of the project. Your work stays there until it is reviewed and merged into `main`.

1. Open https://github.com/ycnpy6/Ecommerce-conversion
2. Click the branch button at the top left (it says **main**).
3. Type your branch name in lower case: `manel`, `rania` or `houssam`.
4. Click **Create branch manel from main**.

### 1.3 Allow Colab to use your GitHub account
1. Open https://colab.research.google.com and sign in with your Google account.
2. **File > Open notebook**, then the **GitHub** tab.
3. Tick the authorisation box or click the GitHub sign-in link, then approve in the GitHub window.
   This lets Colab read and save notebooks in repositories you have access to.

### 1.4 Check Colab works and create your notebook (first time only)
Colab's GitHub tab only lists notebooks (`.ipynb` files) that already exist on the chosen branch.
Your own notebook does not exist yet, so start from the template `notebooks/00_colab_setup_check.ipynb`:

1. Colab: **File > Open notebook > GitHub tab**, type `ycnpy6/Ecommerce-conversion`, press Enter,
   keep branch **main**, click `notebooks/00_colab_setup_check.ipynb`.
   (Direct link: https://colab.research.google.com/github/ycnpy6/Ecommerce-conversion/blob/main/notebooks/00_colab_setup_check.ipynb)
2. **Runtime > Run all.** If the setup cell asks you to restart, do **Runtime > Restart session**, then **Run all** again.
3. Check the last cell's output: `raw CSV SHA-256 ok: True`, `raw data shape: (12330, 18)`,
   `split: {'train': 9764, 'test': 2441}`. If not, stop and send the output to Yacine.
4. **File > Save a copy in GitHub**: repository `ycnpy6/Ecommerce-conversion`, **your branch**, file path
   `notebooks/02_regression.ipynb` (or `03_classification.ipynb`, `04_clustering_pca.ipynb`),
   message `Create my notebook`. Untick "Include a link to Colaboratory". Click **OK**.
   Colab opens your new notebook in a new tab.
5. In your new notebook: change `BRANCH = "main"` to your branch name in the setup cell, delete the
   markdown intro and the check cell, give it your own title, and save again to GitHub (section 4.1).

From now on, always open **your** notebook **from GitHub on your branch** (section 3), not from "Recent".
Do not save anything into `00_colab_setup_check.ipynb` itself: it belongs to Yacine.

---

## 2. The setup cell

Every notebook in the project starts with this exact cell. It does nothing harmful on a local machine,
and on Colab it:
1. downloads (clones) the project from GitHub into `/content/Ecommerce-conversion`, on the branch you choose;
2. on later runs, downloads your newest commits instead (`git pull`);
3. installs the exact library versions from `requirements.txt`;
4. moves into the project folder, so that `from src import ...` and all the relative paths in `src/config.py` work.

```python
# === SETUP CELL: run first. Works on Google Colab and on a local machine. ===
import os, sys, subprocess
from pathlib import Path

REPO_URL = "https://github.com/ycnpy6/Ecommerce-conversion.git"
BRANCH = "main"  # put your own branch here (e.g. "manel") to test your src/ file
IN_COLAB = "google.colab" in sys.modules

if sys.version_info < (3, 12):
    raise RuntimeError(f"Python {sys.version.split()[0]} is too old: requirements.txt needs Python 3.12+.")

def find_root():
    # The project root is the folder that contains src/config.py.
    # Also look in ./Ecommerce-conversion: after a Colab restart we are back in /content.
    for folder in [Path.cwd() / "Ecommerce-conversion", Path.cwd(), *Path.cwd().parents]:
        if (folder / "src" / "config.py").exists():
            return folder
    return None

root = find_root()
if IN_COLAB:
    if root is None:
        # First run in this Colab session: download the project next to the notebook.
        subprocess.run(["git", "clone", "-q", "-b", BRANCH, REPO_URL, "Ecommerce-conversion"], check=True)
        root = Path.cwd() / "Ecommerce-conversion"
    else:
        # Later runs: get the latest commits of the branch (fails safely if there are local edits).
        subprocess.run(["git", "-C", str(root), "pull", "-q", "--ff-only"], check=False)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(root / "requirements.txt")], check=True)
    # If Colab had already loaded an older version, it keeps using it until the runtime restarts.
    from importlib.metadata import version
    stale = [p for p in ["numpy", "pandas", "sklearn", "matplotlib"]
             if p in sys.modules and sys.modules[p].__version__ != version("scikit-learn" if p == "sklearn" else p)]
    if stale:
        raise SystemExit(f"Updated {stale}. Click Runtime > Restart session, then run this cell again.")
elif root is None:
    raise FileNotFoundError("Project not found: open this notebook from inside the project folder.")

os.chdir(root)  # every path in src/config.py is relative to this folder
if str(root) not in sys.path:
    sys.path.insert(0, str(root))  # makes "from src import ..." work
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
print(f"Colab: {IN_COLAB} | project: {root} | commit: {commit or 'unknown'}")
```

Expected output on Colab (the commit code changes over time):
```
Colab: True | project: /content/Ecommerce-conversion | commit: 1a2b3c4
```

> **"Updated [...]. Click Runtime > Restart session"**: this is normal on the first run of a new Colab session.
> Colab had already loaded its own older numpy/pandas. Click **Runtime > Restart session**, run the setup cell
> again, then continue. You will not see this message again in the same session.

**Important:** the notebook you are editing is *not* inside the `/content/Ecommerce-conversion` folder.
It lives on GitHub and is saved with **File > Save a copy in GitHub**. The folder is only a working copy of the code
and data, and Colab deletes it when the session ends.

---

## 3. Daily routine

1. **Open your notebook from GitHub**, either:
   - Colab: **File > Open notebook > GitHub tab**, type `ycnpy6/Ecommerce-conversion`, choose **your branch**,
     click your notebook; or
   - the direct link (replace the branch and file name):
     `https://colab.research.google.com/github/ycnpy6/Ecommerce-conversion/blob/manel/notebooks/02_regression.ipynb`
2. Run the setup cell. Check that the printed commit matches the latest commit on your branch on GitHub.
3. Work. Use the shared functions from `src/preprocessing.py` (see the README for the usage example for your task).
4. **Save to GitHub often** (section 4.1), at least every hour and always before closing the tab.
   Colab does not save to GitHub automatically: if the session times out, unsaved work is lost.
5. Before asking for a review, do **Runtime > Restart session and run all** and check that every cell runs
   without errors from top to bottom.

---

## 4. How to commit your work

### 4.1 Your notebook: "Save a copy in GitHub"
1. **File > Save a copy in GitHub**.
2. Fill the dialog:
   - **Repository:** `ycnpy6/Ecommerce-conversion`
   - **Branch:** your branch (`manel`, `rania` or `houssam`), **never `main`**
   - **File path:** `notebooks/02_regression.ipynb` (your own file name; the same path every time)
   - **Commit message:** a short sentence saying what changed, e.g. `Add cross-validated ridge baseline`
   - **Include a link to Colaboratory:** untick it (it adds a badge cell at the top of the notebook).
3. Click **OK**. Check on GitHub (switch to your branch) that the commit appears.

The cell outputs (tables, figures) are saved with the notebook, so the group can read your results on GitHub
without running anything.

### 4.2 Your Python file in `src/`, option A (recommended): the GitHub website
Use this for `src/linear_regression_numpy.py`, `src/feature_engineering.py` or `src/pca_utils.py`.

1. Open the repository on GitHub and **switch to your branch** (branch button at the top left).
2. Open the `src` folder.
   - First time: **Add file > Create new file**, name it e.g. `linear_regression_numpy.py`.
   - Later: click your file, then the pencil icon (**Edit**).
3. Paste or edit the code.
4. Click **Commit changes...**, write a message, keep **Commit directly to the `manel` branch** selected,
   click **Commit changes**.
5. In Colab, use the new code: **Runtime > Restart session**, then run the setup cell (it pulls your new commit),
   then the rest of the notebook. The restart is needed because Python keeps the old version of an
   imported module in memory.

### 4.3 Your Python file in `src/`, option B (advanced): git from Colab
Use this only if you prefer editing the `.py` file in Colab's file panel (folder icon on the left;
double-click a file to edit it). The edits are made inside `/content/Ecommerce-conversion` and are **lost when the
session ends** unless you push them.

**One-time: create a token.** GitHub needs a token instead of your password.
1. GitHub: profile picture > **Settings > Developer settings > Personal access tokens > Tokens (classic) >
   Generate new token (classic)**.
2. Note: `colab-ml-project`; Expiration: 30 days; scope: tick **public_repo** only. Click **Generate token**.
   (Use a classic token: a fine-grained token cannot access a repository owned by another person's account.)
3. Copy the token (it starts with `ghp_`). It is shown only once. Never paste it in a notebook cell or a file.
4. In Colab, click the **key icon** (Secrets) in the left panel > **Add new secret**:
   name `GH_TOKEN`, value = your token, and switch on **Notebook access**.

**Each time: run this cell** (after the setup cell, which defines `BRANCH` and moves into the project folder).
Delete the cell before saving the notebook, or keep it at the very end; it contains no secret.

```python
# Commit and push my src/ file to my branch. The token is read from Colab Secrets, never printed.
from google.colab import userdata

NAME, EMAIL = "Your Name", "you@example.com"   # shown as the author of the commit
FILES = ["src/linear_regression_numpy.py"]     # ONLY your own files
MESSAGE = "Describe what changed"

token = userdata.get("GH_TOKEN")
url = f"https://{token}@github.com/ycnpy6/Ecommerce-conversion.git"

def git(*args):
    result = subprocess.run(["git", *args], capture_output=True, text=True)
    print((result.stdout + result.stderr).replace(token, "***"))  # hide the token in any message

git("config", "user.name", NAME)
git("config", "user.email", EMAIL)
git("add", *FILES)
git("commit", "-m", MESSAGE)
git("pull", "--rebase", url, BRANCH)  # include commits made meanwhile, e.g. by "Save a copy in GitHub"
git("push", url, f"HEAD:{BRANCH}")
```

Check on GitHub that the commit appears on your branch.

---

## 5. Getting your work reviewed and merged (pull request)

Open the pull request (PR) **on your first day**, even before your work is finished. It lets Yacine follow
your progress and makes it easy to receive updates from `main`.

1. On GitHub, a yellow banner shows **"manel had recent pushes" > Compare & pull request**.
   Otherwise: **Pull requests > New pull request**, base: `main`, compare: `manel`.
2. Title: e.g. `Regression: numpy linear regression and notebook`.
3. Click the arrow next to **Create pull request** and choose **Create draft pull request** while you are still working.
4. When finished: run all cells on a fresh session (section 3, step 5), save, then click
   **Ready for review** on the PR and tell Yacine.
5. Yacine reviews, asks for changes if needed (you fix them on the same branch: the PR updates itself),
   and merges into `main`.

**Getting updates from `main`** (for example when Yacine adds new shared functions): on your PR page,
click **Update branch**. Then in Colab: **Runtime > Restart session** and run the setup cell.
If GitHub reports a conflict, do not try to solve it alone: tell Yacine.

**Team deadline: work merged by 24 December** (project due 25 December).

---

## 6. Troubleshooting

| Problem | Cause and fix |
|---|---|
| `Updated ['numpy', ...]. Click Runtime > Restart session` | Normal on the first run of a session. Restart the session, run the setup cell again. |
| `UserWarning: Pandas requires version '1.5.0' or newer of 'bottleneck'` | Harmless. Colab ships an old optional speed-up library; pandas simply does not use it. Results are identical. Ignore it. |
| `Python 3.x is too old` | The Colab runtime has an old Python. **Runtime > Change runtime type**, choose the latest runtime version; or tell Yacine. |
| `fatal: Remote branch manel not found` | Your branch does not exist yet (section 1.2), or there is a typo in `BRANCH`. |
| `ModuleNotFoundError: No module named 'src'` | The setup cell was not run in this session. Run it first. |
| My new `src/` code is not used | Restart the session and run the setup cell (section 4.2, step 5). Check the printed commit. |
| No notebook shows up in Colab's GitHub tab | Colab lists only `.ipynb` files on the selected branch. Choose branch `main` and open `00_colab_setup_check.ipynb` (section 1.4). Your own notebook appears only after you saved it on your branch. |
| Your branch is missing from the "Save a copy in GitHub" dialog | You have not accepted the invitation (1.1), or the branch was not created (1.2). Reload the page. |
| `Permission denied` / `403` when pushing (option B) | Invitation not accepted, token expired, or the token lacks the `public_repo` scope. |
| `pull --ff-only` printed a warning | You edited files inside the cloned folder. Push them (4.3) or, to discard them, **Runtime > Disconnect and delete runtime** and start again. |
| I saved to `main` by mistake | Do not push again. Tell Yacine; it is easy to undo. |

---

## 7. Working on your own computer instead (optional)

Requires Python 3.12 or newer and git.

```bash
git clone -b manel https://github.com/ycnpy6/Ecommerce-conversion.git
cd Ecommerce-conversion
python -m venv .venv
# Windows:  .venv\Scripts\activate      Mac/Linux:  source .venv/bin/activate
pip install -r requirements-local.txt
jupyter notebook
```

The same setup cell works locally (it just moves into the project folder). Commit with
`git add <your files>`, `git commit -m "message"`, `git push`.
