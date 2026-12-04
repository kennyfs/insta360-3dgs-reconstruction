// errs.mjs PORT URL: load URL in the first page tab and print console errors and exceptions for 8 s.
const [port, url] = process.argv.slice(2);
const tab = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find((t) => t.type === "page");
const ws = new WebSocket(tab.webSocketDebuggerUrl); await new Promise((r) => ws.addEventListener("open", r, { once: true }));
let id = 0; const send = (method, params = {}) => ws.send(JSON.stringify({ id: ++id, method, params }));
ws.addEventListener("message", (e) => { const m = JSON.parse(e.data);
  if (m.method === "Runtime.exceptionThrown") console.log("EXC", m.params.exceptionDetails.exception?.description ?? m.params.exceptionDetails.text);
  if (m.method === "Runtime.consoleAPICalled" && ["error", "warning"].includes(m.params.type)) console.log(m.params.type, m.params.args.map((a) => a.value ?? a.description).join(" "));
  if (m.method === "Log.entryAdded") console.log("LOG", m.params.entry.level, m.params.entry.text, m.params.entry.url ?? ""); });
send("Runtime.enable"); send("Log.enable"); send("Page.navigate", { url });
setTimeout(() => process.exit(0), 8000);
