"""Offline inventory of tracked files; never rewrites data or evidence."""
import ast
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


def audit():
    paths = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
    files = [ROOT / p for p in paths if p]
    result = {'tracked_files': len(files), 'extensions': {}, 'broken_local_links': [],
              'syntax_errors': [], 'json_errors': [], 'csv_errors': [], 'csv_inventory': [],
              'scope': 'Tracked files only. Local Markdown target paths (not anchors), Python syntax, JSON parsing and CSV shape. No remote URL, runtime or scientific certification.'}
    for path in files:
        ext = path.suffix.lower()
        result['extensions'][ext] = result['extensions'].get(ext, 0) + 1
        rel = path.relative_to(ROOT).as_posix()
        if ext not in {'.py', '.json', '.md', '.csv'}:
            continue
        try:
            text = path.read_text(encoding='utf-8-sig')
            if ext == '.py':
                ast.parse(text, filename=rel)
            elif ext == '.json':
                json.loads(text)
            elif ext == '.md':
                fenced = False
                for n, line in enumerate(text.splitlines(), 1):
                    if line.lstrip().startswith(('```', '~~~')):
                        fenced = not fenced
                    if fenced:
                        continue
                    for target in re.findall(r'\]\((<[^>]+>|[^)]+)\)', line):
                        target = target.strip('<>').split(' "')[0]
                        if urlsplit(target).scheme or target.startswith(('#', '//')):
                            continue
                        dest = unquote(target.split('#')[0].split('?')[0])
                        resolved = ROOT / dest.lstrip('/') if dest.startswith('/') else path.parent / dest
                        if dest and (not resolved.resolve().is_relative_to(ROOT) or not resolved.exists()):
                            result['broken_local_links'].append({'file': rel, 'line': n, 'target': target})
            else:
                dialect = csv.Sniffer().sniff(text[:16384], delimiters=',;\t')
                reader = csv.reader(text.splitlines(), dialect)
                header = next(reader)
                count = 0
                bad = 0
                for row in reader:
                    count += 1
                    bad += len(row) != len(header)
                result['csv_inventory'].append({'file': rel, 'rows': count, 'columns': len(header), 'ragged_rows': bad, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
                if bad:
                    result['csv_errors'].append({'file': rel, 'ragged_rows': bad})
        except (ValueError, SyntaxError, UnicodeError, csv.Error, StopIteration) as exc:
            key = 'syntax_errors' if ext == '.py' else 'json_errors' if ext == '.json' else 'csv_errors'
            result[key].append({'file': rel, 'error': str(exc)})
    return result


if __name__ == '__main__':
    result = audit()
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if output:
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'csv_inventory'}, ensure_ascii=False, indent=2))
