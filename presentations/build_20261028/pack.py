import os, sys, zipfile
src, out = sys.argv[1], sys.argv[2]
files = [os.path.relpath(os.path.join(d, f), src) for d, _, fs in os.walk(src) for f in fs]
files.sort(key=lambda f: (f != '[Content_Types].xml', f))
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for f in files: z.write(os.path.join(src, f), f)
