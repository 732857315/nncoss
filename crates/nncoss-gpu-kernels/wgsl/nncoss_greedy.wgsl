// Integer ordering preserves subnormals and handles signed zero as a tie.
@group(0) @binding(0) var<storage,read> raw:array<u32>;
@group(0) @binding(1) var<storage,read_write> choice:array<u32>;
@group(0) @binding(2) var<storage,read> config:array<u32>;
var<workgroup> keys:array<u32,256>;
var<workgroup> ids:array<u32,256>;

@compute @workgroup_size(256)
fn nncoss_greedy(@builtin(local_invocation_index) lane:u32) {
    // Generators take the first maximum, historical CLI comparisons use
    // total_cmp and the final maximum (including the signed-zero distinction).
    let total = config[1] != 0u;
    var best=0u;
    var id=0xffffffffu;
    for (var i=lane; i<config[0]; i+=256u) {
        let b=raw[i];
        let mag=b&0x7fffffffu;
        var k=select(b^0x80000000u, ~b, b>=0x80000000u);
        if (!total && mag==0u) { k=0x80000000u; }
        if (!total && mag>=0x7f800000u) { k=0xffffffffu; }
        if (k>best || (total && k==best)) { best=k; id=i; }
    }
    keys[lane]=best;
    ids[lane]=id;
    workgroupBarrier();
    for (var stride=128u; stride>0u; stride=stride/2u) {
        if (lane<stride) {
            let k=keys[lane+stride];
            let j=ids[lane+stride];
            if (j!=0xffffffffu && (id==0xffffffffu || k>best || (k==best && select((j < id),(j > id),total)))) {
                best=k;
                id=j;
                keys[lane]=k;
                ids[lane]=j;
            }
        }
        workgroupBarrier();
    }
    if (lane==0u) { choice[0]=select(id,0xffffffffu,!total && best==0xffffffffu); }
}
