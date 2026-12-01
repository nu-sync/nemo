  // Each lane owns four channels in each of two rows of a 16x16 A fragment.
  // Resolve the stable sorted rows once, before walking the K tiles.
  static_assert(TM == 1 && align_K && K % SK == 0);
  const short2 input_lane = BaseNAXFrag::get_coord();
  const short live_rows = rows_in_bounds ? SM : sgp_sm;
  const int sorted_row = y_row + tm + input_lane.y;
  const int src0 = sg_active && input_lane.y < live_rows
      ? int(source_offsets[sorted_row]) : -1;
  const int src1 = sg_active && input_lane.y + 8 < live_rows
      ? int(source_offsets[sorted_row + 8]) : -1;
  const device bfloat4* source = reinterpret_cast<const device bfloat4*>(x);
  auto load_a = [&](thread NAXTile<T, TM, TK>& tile, int channel) {
    STEEL_PRAGMA_UNROLL
    for (short fk = 0; fk < TK; ++fk) {
      const int column = (channel + fk * 16 + input_lane.x) / 4;
      const bfloat4 a0 = src0 >= 0 ? source[src0 + column] : bfloat4(0);
      const bfloat4 a1 = src1 >= 0 ? source[src1 + column] : bfloat4(0);
      thread auto& frag = tile.frag_at(0, fk);
      STEEL_PRAGMA_UNROLL
      for (short c = 0; c < 4; ++c) {
        frag[c] = a0[c];
        frag[4 + c] = a1[c];
      }
    }
  };
