import { createServer } from "node:http";
import { readFileSync } from "node:fs";

const port = Number(process.env.PORT ?? 5173);
createServer((_req, res) => {
  res.writeHead(200, { "content-type": "text/html; charset=utf-8" });
  res.end(readFileSync(new URL("../src/index.html", import.meta.url)));
}).listen(port, "127.0.0.1", () => console.log(`apps/studio: http://127.0.0.1:${port}`));
