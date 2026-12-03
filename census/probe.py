"""Probe Census 2025-11-08 LTS: human scVI embedding metadata, shape, primary-cell count."""
import cellxgene_census
from cellxgene_census.experimental import get_embedding_metadata_by_name
import tiledbsoma as soma

V = "2025-11-08"
meta = get_embedding_metadata_by_name("scvi", "homo_sapiens", V, "obs_embedding")
print({k: meta[k] for k in meta if k not in ("notes",)})
uri = f"s3://cellxgene-contrib-public/contrib/cell-census/soma/{V}/{meta['id']}"
with soma.open(uri, context=soma.SOMATileDBContext(tiledb_config={"vfs.s3.no_sign_request": "true", "vfs.s3.region": "us-west-2"})) as e:
    print("embedding", type(e).__name__, e.shape, e.schema)
    print("nnz", e.nnz)
with cellxgene_census.open_soma(census_version=V) as c:
    obs = c["census_data"]["homo_sapiens"].obs
    print("obs count", obs.count)
    prim = obs.read(value_filter="is_primary_data == True", column_names=["soma_joinid"]).concat()
    j = prim["soma_joinid"].to_numpy()
    print("primary cells", len(j), "joinid range", j.min(), j.max())
