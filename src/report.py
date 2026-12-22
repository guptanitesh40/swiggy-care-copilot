"""Helpers for writing the Markdown reports in docs/.

Several scripts contribute to the same report (for example data.py and features.py both
write to docs/data_audit.md). Each script owns named sections, delimited by HTML comments,
so re-running one script replaces only its own sections and every number in a report is
the output of the code that last ran.
"""
import os
import re

import pandas as pd


def write_section(path, key, markdown, title=None):
    """Insert or replace the section `key` of the Markdown file at `path`."""
    begin, end = f"<!-- BEGIN {key} -->", f"<!-- END {key} -->"
    block = f"{begin}\n{markdown.strip()}\n{end}"
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            text = f.read()
    else:
        text = f"# {title}\n" if title else ""
    pattern = re.compile(re.escape(begin) + r".*?" + re.escape(end), re.S)
    if pattern.search(text):
        text = pattern.sub(lambda _: block, text)
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text if text.endswith("\n") else text + "\n")


def md_table(df, index=False, floatfmt=".4f"):
    """Render a DataFrame as a GitHub Markdown table (integer columns stay whole numbers)."""
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_integer_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]):
            df[col] = df[col].astype(object)
    return df.to_markdown(index=index, floatfmt=floatfmt)


def series_table(s, key_name, value_name, floatfmt=".4f"):
    """Render a Series as a two-column Markdown table."""
    return md_table(pd.DataFrame({key_name: s.index, value_name: s.values}), floatfmt=floatfmt)
