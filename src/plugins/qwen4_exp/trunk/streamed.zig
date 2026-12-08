//! Routed experts streamed from the pack (`stream_experts`, `sdk/weights/streamed.zig`): such a layer runs on the SDK
//! MoE block, which owns the streamed arm, over the trunk's own router and gated shared expert. Layers in memory keep
//! the trunk's MoE (`trunk/moe.zig`).

const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const sdk_moe = @import("../../../sdk/bases/blocks/moe.zig");
const Linear = @import("../../../sdk/bases/blocks/linear.zig").Linear;
const routed = @import("../../../sdk/weights/routed.zig");
const MoeMlpWeights = @import("../../../sdk/blocks/moe/weights.zig").MoeMlpWeights;
const fp8_rows = @import("../../../sdk/quant/fp8_rows.zig");
const Trunk = @import("../trunk.zig").Trunk;

/// The SDK block's weights for the trunk's layer `mw`: its router, its gated shared expert and its expert banks' quant
/// params. A layout the block's streamed arm does not run is refused by name.
pub fn blockWeights(self: *const Trunk, mw: *const MoeMlpWeights) !sdk_moe.Moe.Weights {
    if (self.outside != null or self.ternary_2bit) return error.StreamedExpertsUnsupported;
    if (self.config.swiglu_limit > 0) return error.StreamedExpertsUnsupported;
    if (mw.expert_bias != null or mw.router_scale != null or mw.per_expert_scale != null or
        mw.gate_expert_scale.ctx != null or mw.up_expert_scale.ctx != null) return error.StreamedExpertScales;
    const hidden: u32 = self.config.hidden_size;
    const gsh = mlx.getShape(mw.switch_gate_w);
    if (gsh.len != 3) return error.StreamedExpertsUnsupported;
    const inter: u32 = @intCast(gsh[1]);
    var w: sdk_moe.Moe.Weights = .{
        .router = try linearOf(self, mw.router_w, mw.router_s, mw.router_b, hidden),
        .route = .softmax,
        .gate = .{ .w = mw.switch_gate_w, .s = mw.switch_gate_s, .b = mw.switch_gate_b, .qp = self.quantParamsHinted(mw.switch_gate_w, mw.switch_gate_s, hidden) },
        .up = .{ .w = mw.switch_up_w, .s = mw.switch_up_s, .b = mw.switch_up_b, .qp = self.quantParamsHinted(mw.switch_up_w, mw.switch_up_s, hidden) },
        .down = .{ .w = mw.switch_down_w, .s = mw.switch_down_s, .b = mw.switch_down_b, .qp = self.quantParamsHinted(mw.switch_down_w, mw.switch_down_s, inter) },
        .top_k = @intCast(self.config.num_experts_per_tok),
        .experts = @intCast(self.config.num_experts),
    };
    // The trunk adds its shared expert only behind its gate (`moeMLP2WithRouter`).
    if (mw.shared_expert_gate_w) |gw| {
        // The shared expert's width, the gate's output: a dense weight is stored `[in, out]` after the load's transpose.
        const gs = mlx.getShape(mw.shared_gate_w);
        const shared_inter: u32 = @intCast(if (mw.shared_gate_s.ctx == null) gs[gs.len - 1] else gs[0]);
        w.shared = .{
            .gate = try linearOf(self, mw.shared_gate_w, mw.shared_gate_s, mw.shared_gate_b, hidden),
            .up = try linearOf(self, mw.shared_up_w, mw.shared_up_s, mw.shared_up_b, hidden),
            .down = try linearOf(self, mw.shared_down_w, mw.shared_down_s, mw.shared_down_b, shared_inter),
            .gate_logit = try linearOf(self, gw, mw.shared_expert_gate_s.?, mw.shared_expert_gate_b.?, hidden),
            .gate_vec = mw.shared_gate_vec,
        };
    }
    return w;
}

/// A projection as the trunk's `qmatmul` reads it, for the SDK block's `Linear`.
fn linearOf(self: *const Trunk, w: mlx.mlx_array, s: mlx.mlx_array, b: mlx.mlx_array, in_dim: u32) !Linear {
    if (fp8_rows.isRowScaledFp8(w, s)) return error.StreamedExpertsUnsupported;
    const qp = self.quantParamsHinted(w, s, in_dim);
    return .{ .w = w, .s = s, .b = b, .bits = qp.bits, .group_size = qp.group_size, .mode = qp.mode };
}

/// Routes every MoE layer's experts through `r`, layer `li` as `r`'s model layer `layers[li]`: those layers run on the
/// SDK block from here on, and the trunk's banks for them are never read again (their arrays stay the map's).
pub fn streamExperts(self: *Trunk, r: routed.Routed, layers: []const u32) !void {
    if (self.dist_tp != null) return error.StreamedExpertsUnsupported;
    if (layers.len != self.moe_layers.len) return error.StreamedLayerMissing;
    const out = try self.allocator.alloc(?sdk_moe.Moe.Weights, self.moe_layers.len);
    errdefer self.allocator.free(out);
    for (self.moe_layers, layers, out) |*lw, layer, *o| {
        o.* = null;
        const mw = switch (lw.mlp) {
            .moe => |*v| v,
            .dense => continue,
        };
        var w = try self.blockWeights(mw);
        try sdk_moe.bindRouted(&w, r, layer);
        o.* = w;
        dropRoutedBanks(mw);
    }
    if (self.streamed_moe.len > 0) self.allocator.free(self.streamed_moe);
    self.streamed_moe = out;
}

/// `mw` without its routed banks, which the stream serves: no eval or arm reaches them.
pub fn dropRoutedBanks(mw: *MoeMlpWeights) void {
    inline for (.{ "gate", "up", "down" }) |p| inline for (.{ "w", "s", "b" }) |f| {
        @field(mw, "switch_" ++ p ++ "_" ++ f) = .{ .ctx = null };
    };
    mw.bank_views = null;
}

/// Layer `li`'s streamed block, or null: the layer's experts are in memory.
pub fn streamedLayer(self: *const Trunk, li: usize) ?*const sdk_moe.Moe.Weights {
    if (li >= self.streamed_moe.len) return null;
    return if (self.streamed_moe[li]) |*w| w else null;
}

/// The SDK block `w` on `x` `[B, S, hidden]`: routed experts plus the gated shared expert.
pub fn moeBlock(self: *Trunk, w: *const sdk_moe.Moe.Weights, x: mlx.mlx_array) !mlx.mlx_array {
    var g = ops.Graph.init(self.allocator, self.s);
    defer g.deinit();
    return g.escape(try sdk_moe.mlp(w, &g, x));
}
