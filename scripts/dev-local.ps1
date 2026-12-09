# Run the backend + frontend on the host against infrastructure in Docker.
#
#   docker compose up -d postgres redis redpanda objectstore qdrant keycloak litellm temporal
#   .\scripts\dev-local.ps1          # APIs :8001/:8002, 5 workers, 5 agent services, web :3000
#   .\scripts\dev-local.ps1 -Stop
#
# Open http://localhost:3000. Logs: .\.dev-logs\<service>.log

param([switch]$Stop)

$root = Split-Path $PSScriptRoot -Parent
$logs = Join-Path $root ".dev-logs"
$pidFile = Join-Path $logs "pids.txt"
New-Item -ItemType Directory -Force $logs | Out-Null

if ($Stop) {
    if (Test-Path $pidFile) {
        Get-Content $pidFile | ForEach-Object { taskkill /T /F /PID $_ 2>$null | Out-Null }
        Remove-Item $pidFile
    }
    "stopped"
    return
}

# 127.0.0.1 (not localhost): Docker publishes on IPv4 only. The token issuer stays
# "localhost:8080" because that is what the browser sees and Keycloak signs.
$env:DATABASE_URL = "postgresql+asyncpg://app_user:app_password@127.0.0.1:5432/ragdb"
$env:DATABASE_ADMIN_URL = "postgresql+asyncpg://postgres:postgres@127.0.0.1:5432/ragdb"
$env:REDIS_URL = "redis://127.0.0.1:6379/0"
$env:KAFKA_BOOTSTRAP = "127.0.0.1:19092"
$env:S3_ENDPOINT = "http://127.0.0.1:9000"
$env:S3_PUBLIC_ENDPOINT = "http://localhost:9000"
$env:QDRANT_URL = "http://127.0.0.1:6333"
$env:LLM_GATEWAY_URL = "http://127.0.0.1:4000"
$env:OIDC_JWKS_URL = "http://127.0.0.1:8080/realms/chatdocs/protocol/openid-connect/certs"
$env:MODEL_CACHE_DIR = Join-Path $root ".models"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:PYTHONUNBUFFERED = "1"
# Distributed agents: Temporal workflow -> A2A agents -> MCP tool servers (all on this host).
$env:AGENT_RUNTIME = "temporal"
$env:TEMPORAL_ADDRESS = "127.0.0.1:7233"
$env:A2A_AGENT_URLS = "http://127.0.0.1:8010,http://127.0.0.1:8011"
$env:MCP_DOCS_URL = "http://127.0.0.1:8020/mcp"
$env:MCP_WEB_URL = "http://127.0.0.1:8021/mcp"
$env:MEMORY_BACKEND = "mem0"
# psycopg's async driver can't use Windows' default event loop: keep checkpoints in memory here.
$env:GRAPH_CHECKPOINTER = "memory"

Set-Location $root
uv run python -m rag_adapters.db.migrate
uv run python -m workers bootstrap

function Start-Svc($name, $exe, $argList, $dir = $root) {
    $p = Start-Process -FilePath $exe -ArgumentList $argList -WorkingDirectory $dir -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $logs "$name.log") -RedirectStandardError (Join-Path $logs "$name.err.log")
    Add-Content $pidFile $p.Id
    "started $name (pid $($p.Id))"
}

$uv = (Get-Command uv).Source
Start-Svc "ingest-api" $uv "run uvicorn ingest_api.main:app --host 127.0.0.1 --port 8001"
Start-Svc "query-api"  $uv "run uvicorn query_api.main:app --host 127.0.0.1 --port 8002"
foreach ($stage in "parser", "chunker", "embedder", "indexer", "relay") {
    Start-Svc "worker-$stage" $uv "run python -m workers $stage"
}
Start-Svc "mcp-docs"         $uv "run python -m agents mcp-docs --host 127.0.0.1"
Start-Svc "mcp-web"          $uv "run python -m agents mcp-web --host 127.0.0.1"
Start-Svc "rag-agent"        $uv "run python -m agents rag-agent --host 127.0.0.1 --public-url http://127.0.0.1:8010"
Start-Svc "research-agent"   $uv "run python -m agents research-agent --host 127.0.0.1 --public-url http://127.0.0.1:8011"
Start-Svc "agent-supervisor" $uv "run python -m agents supervisor"

# Sign-in route handlers (server side): confidential Keycloak client.
$env:KEYCLOAK_URL = "http://127.0.0.1:8080/realms/chatdocs"
$env:KEYCLOAK_CLIENT_ID = "docmind-web"
if (-not $env:KEYCLOAK_CLIENT_SECRET) { $env:KEYCLOAK_CLIENT_SECRET = "docmind-local-dev-secret" }
if (-not $env:KEYCLOAK_PROVISIONER_SECRET) { $env:KEYCLOAK_PROVISIONER_SECRET = "docmind-provisioner-local-secret" }
$env:DEV_INGEST_API = "http://127.0.0.1:8001"
$env:DEV_QUERY_API = "http://127.0.0.1:8002"
$npm = (Get-Command npm.cmd).Source
# next dev keeps every compiled route in memory; the default heap runs out after a while
$env:NODE_OPTIONS = "--max-old-space-size=4096"
Start-Svc "web" $npm "run dev" (Join-Path $root "apps\web")
"open http://localhost:3000"
