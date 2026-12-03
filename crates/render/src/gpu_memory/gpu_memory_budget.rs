use super::AUTO_CACHE_BUDGET_BYTES;

/// The GPU memory budget setting: automatic, or a number of megabytes the user chose
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuMemoryBudget {
    /// The user's budget in bytes; None is automatic
    pub chosen_bytes: Option<u64>,
}

impl GpuMemoryBudget {
    /// The setting's value: 0 is automatic
    pub fn from_megabytes(megabytes: u32) -> Self {
        Self { chosen_bytes: (megabytes > 0).then(|| u64::from(megabytes) << 20) }
    }

    /// Bytes the cached inputs may hold before the least recently used are evicted
    pub fn bytes(self) -> u64 {
        self.chosen_bytes.unwrap_or(AUTO_CACHE_BUDGET_BYTES)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_follows_the_setting_else_the_automatic_budget() {
        assert_eq!(GpuMemoryBudget::from_megabytes(512).bytes(), 512 << 20, "a chosen budget wins");
        assert_eq!(GpuMemoryBudget::from_megabytes(0).bytes(), AUTO_CACHE_BUDGET_BYTES, "0 is automatic");
    }
}
