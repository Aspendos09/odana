# Review rules (read-only task)
- Do NOT edit source files. The only file you may write is REVIEW_NOTES.md.
- Step 1: run `git ls-files | xargs wc -l` once. Write the file list as a checklist at the top of REVIEW_NOTES.md.
- Review ONE file at a time. Read it in ranges of at most 200 lines (offset/limit). Never read a whole large file.
- After finishing each file, BEFORE opening the next one, append to REVIEW_NOTES.md:
  `## <path>` then one line per finding: `- L<line>: <bug> | evidence: <code quoted> | severity: high/med/low`
  or `- no findings`. Then tick the file in the checklist.
- Never re-read a file that is already ticked. If you lost context, read REVIEW_NOTES.md instead.
- Prefer `grep -n` to locate definitions over reading.
- Skip .svg and .md files.
- Final answer (in Turkish): only the findings from REVIEW_NOTES.md, highest severity first.
