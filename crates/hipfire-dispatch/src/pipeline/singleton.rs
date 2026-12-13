// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 Björn Bösel
// hipfire — see LICENSE and NOTICE in the project root.

/// Bind one non-batch-exact sub-program (up to a whole decode) to each
/// compact row in order. The body can reuse the same scratch on each call.
pub fn run(
    tokens: &[u32],
    positions: &[usize],
    row_slot: Option<&[usize]>,
    mut body: impl FnMut(usize, usize, u32, usize) -> Result<(), String>,
) -> Result<(), String> {
    let slots = row_slot.ok_or("singleton rows require an explicit lane map")?;
    if positions.len() != tokens.len() || slots.len() != tokens.len() {
        return Err("singleton tokens, positions and lanes must have equal lengths".into());
    }
    for (row, &slot) in slots.iter().enumerate() {
        body(row, slot, tokens[row], positions[row])?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn sparse_rows_use_their_own_slots_and_stop_on_error() {
        let mut calls = Vec::new();
        let result = super::run(
            &[5, 6, 7],
            &[10, 4, 8],
            Some(&[2, 0, 3]),
            |row, slot, token, pos| {
                calls.push((row, slot, token, pos));
                if slot == 0 {
                    Err("decode".into())
                } else {
                    Ok(())
                }
            },
        );
        assert_eq!(result, Err("decode".into()));
        assert_eq!(calls, [(0, 2, 5, 10), (1, 0, 6, 4)]);
    }
}
