// Signed packed i8 dot product for devices without the optional Vulkan feature.
fn dot4(codes: u32, activations: u32) -> i32 {
    var sum = 0i;
    for (var j = 0u; j < 4u; j++) {
        let a = bitcast<i32>(activations << (24u - 8u * j)) >> 24u;
        let b = bitcast<i32>(codes << (24u - 8u * j)) >> 24u;
        sum += b * a;
    }
    return sum;
}
