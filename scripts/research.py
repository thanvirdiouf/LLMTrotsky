"""Run a historical Python tool against the local research data."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REVISION = 'e50dc8710d5837f11c2bfd3e3e8f534aa0cdce15'


def main():
    if len(sys.argv) == 1:
        sys.exit('Usage: python scripts/research.py scripts/TOOL.py [args] or -m unittest discover -s tests')
    with tempfile.TemporaryDirectory(prefix='trotsky-') as tmp:
        tree = Path(tmp)
        archive = subprocess.check_output(['git', 'archive', REVISION, '--', '.', ':(exclude)training'], cwd=ROOT)
        subprocess.run(['tar', '-xf', '-'], input=archive, cwd=tree, check=True)
        # Keep private inputs and run outputs in place. Never overlay current code.
        for name in ('corpus_mia', 'datasets', 'evaluation', 'notebooks', 'reviews', 'training',
                     'delivery', '.venv-kaggle', '.venv-tokenizer', '.kaggle', '.research-archive'):
            (tree/name).symlink_to(ROOT/name)
        for path in (ROOT/'config').glob('*.json'):
            target = tree/'config'/path.name
            if not target.exists():
                target.symlink_to(path)
        git_dir = subprocess.check_output(['git', 'rev-parse', '--absolute-git-dir'], cwd=ROOT, text=True)
        return subprocess.call([sys.executable, *sys.argv[1:]], cwd=tree,
                               env=dict(os.environ, GIT_DIR=git_dir.strip(), GIT_WORK_TREE=tmp))


if __name__ == '__main__':
    sys.exit(main())
