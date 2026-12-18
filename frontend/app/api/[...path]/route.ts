type Context = { params: Promise<{ path: string[] }> };
type StreamingRequest = RequestInit & { duplex?: "half" };

async function forward(request: Request, context: Context) {
  const { path } = await context.params;
  const route = path.join("/");
  const valid = request.method === "POST" ? route === "upload" :
    /^(health|sample|mesh\/[a-z0-9-]+|slice\/[a-z0-9-]+\/(axial|sagittal|coronal)\/\d+)$/.test(route);
  if (!valid) return Response.json({ detail: "Unknown API route." }, { status: 404 });

  const url = new URL("/api/" + route, process.env.API_ORIGIN ?? "http://127.0.0.1:8000");
  url.search = new URL(request.url).search;
  const headers = new Headers();
  for (const name of ["content-type", "content-length"]) {
    const value = request.headers.get(name);
    if (value) headers.set(name, value);
  }
  const init: StreamingRequest = { method: request.method, headers, cache: "no-store", signal: request.signal };
  if (request.method === "POST") {
    init.body = request.body;
    init.duplex = "half";
  }
  try {
    const upstream = await fetch(url, init);
    return new Response(upstream.body, {
      status: upstream.status,
      headers: {
        "Content-Type": upstream.headers.get("content-type") ?? "application/octet-stream",
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
      },
    });
  } catch {
    return Response.json({ detail: "The imaging service is unavailable." }, {
      status: 502, headers: { "Cache-Control": "no-store" },
    });
  }
}

export const GET = forward;
export const POST = forward;
