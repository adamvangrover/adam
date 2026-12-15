import http from "node:http";
import fs from "node:fs";
import path from "node:path";

const SITE_DIR = path.resolve(process.cwd(), "..", "..", "_site");
const PORT = Number(process.env.E2E_PORT || 4173);
const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".ico": "image/x-icon",
  ".yaml": "text/yaml; charset=utf-8",
};

const server = http.createServer((req, res) => {
  const urlPath = (req.url || "/").split("?")[0];
  if (urlPath === "/" || urlPath === "/adam") {
    res.writeHead(302, { Location: "/adam/" });
    res.end();
    return;
  }
  if (!urlPath.startsWith("/adam/")) {
    res.writeHead(404);
    res.end("Not Found");
    return;
  }
  let rel = decodeURIComponent(urlPath.slice("/adam/".length));
  if (!rel || rel.endsWith("/")) rel += "index.html";
  const target = path.resolve(SITE_DIR, rel);
  if (!target.startsWith(SITE_DIR) || !fs.existsSync(target) || fs.statSync(target).isDirectory()) {
    res.writeHead(404);
    res.end("Not Found");
    return;
  }
  const ext = path.extname(target).toLowerCase();
  res.writeHead(200, { "Content-Type": MIME[ext] || "application/octet-stream" });
  fs.createReadStream(target).pipe(res);
});

server.listen(PORT, "127.0.0.1", () => {
  console.log(`Serving ${SITE_DIR} at http://127.0.0.1:${PORT}/adam/`);
});
