#!/usr/bin/env bash
# Run from the repository root on a Linux host with Docker, NVIDIA runtime and uv.
set -eu
base="$PWD/native"
coord=prestodb/presto@sha256:b2a7baab815d4616d4fa34942c8d107b09a2e44960a9e6990e3c1c439c384d06
worker=prestodb/presto-native@sha256:d2d59d02dd7063d8ce6ea2d69a2fcf1121902702945153938133a6a2eeec70dc
mkdir "$base"
mkdir -p "$base"/{catalog,data,worker/catalog}
cat > "$base/config.properties" <<EOF
coordinator=true
node-scheduler.include-coordinator=false
http-server.http.port=8080
discovery-server.enabled=true
discovery.uri=http://127.0.0.1:8080
native-execution-enabled=true
EOF
cat > "$base/catalog/hive.properties" <<EOF
connector.name=hive-hadoop2
hive.metastore=file
hive.metastore.catalog.dir=file:///tmp/warehouse
hive.non-managed-table-creates-enabled=true
EOF
echo connector.name=hive > "$base/worker/catalog/hive.properties"
cat > "$base/worker/node.properties" <<EOF
node.environment=test
node.internal-address=127.0.0.1
node.location=local
node.id=aoc-native
EOF
cat > "$base/worker/config.properties" <<EOF
discovery.uri=http://127.0.0.1:8080
presto.version=0.300-01f660f
http-server.http.port=7777
shutdown-onset-sec=1
runtime-metrics-collection-enabled=true
use-mmap-allocator=false
cudf.enabled=false
EOF
echo cudf.enabled=false > "$base/worker/velox.properties"

wait_for_worker() {
    for i in {1..90}; do
        if curl -fsS http://127.0.0.1:18080/v1/cluster 2>/dev/null | grep -q '"activeWorkers":1'; then
            return
        fi
        sleep 2
    done
    echo "Presto worker did not register" >&2
    exit 1
}

coordinator_id=$(docker run --rm -d -p 127.0.0.1:18080:8080 \
    -v "$base/config.properties:/opt/presto-server/etc/config.properties:ro" \
    -v "$base/catalog:/opt/presto-server/etc/catalog:ro" \
    -v "$base/data:/bench:ro" "$coord")
cleanup() {
    if [[ -n ${worker_id:-} ]]; then
        docker logs "$worker_id" > "$base/worker.log" 2>&1
        docker stop "$worker_id" >/dev/null
    fi
    docker stop "$coordinator_id" >/dev/null
}
trap cleanup EXIT
worker_id=$(docker run --rm -d --gpus all --network "container:$coordinator_id" \
    -v "$base/worker:/opt/presto-server/etc:ro" -v "$base/data:/bench:ro" "$worker")
wait_for_worker
uv run presto_day04.py prepare
for enabled in true false; do
    args=()
    if [[ "$enabled" == true ]]; then
        args+=(--gpu)
    fi
    sed -i "s/^cudf.enabled=.*/cudf.enabled=$enabled/" "$base/worker/config.properties"
    echo "cudf.enabled=$enabled" > "$base/worker/velox.properties"
    docker restart "$worker_id"
    sleep 15
    wait_for_worker
    uv run presto_day04.py run --single "${args[@]}" > "$base/single-$enabled.jsonl"
    uv run presto_day04.py run "${args[@]}" > "$base/presto-$enabled.jsonl"
done
