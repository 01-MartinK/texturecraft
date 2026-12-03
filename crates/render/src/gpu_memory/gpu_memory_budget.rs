use super::FALLBACK_BUDGET_BYTES;

/// The GPU memory budget setting: automatic, or a number of megabytes the user chose
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuMemoryBudget {
    /// The user's budget in bytes; None follows the system
    pub chosen_bytes: Option<u64>,
}

impl GpuMemoryBudget {
    /// The setting's value: 0 is automatic
    pub fn from_megabytes(megabytes: u32) -> Self {
        Self { chosen_bytes: (megabytes > 0).then(|| u64::from(megabytes) << 20) }
    }

    /// Bytes the cached inputs may hold on `backend`; None where wgpu holds allocations to the
    /// operating system's budget itself
    pub fn bytes(self, backend: wgpu::Backend) -> Option<u64> {
        if self.chosen_bytes.is_some() {
            return self.chosen_bytes;
        }

        match backend {
            wgpu::Backend::Vulkan | wgpu::Backend::Dx12 => None,
            _ => Some(FALLBACK_BUDGET_BYTES),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_follows_the_setting_then_the_system_then_the_fallback() {
        let chosen = GpuMemoryBudget::from_megabytes(512);
        let automatic = GpuMemoryBudget::from_megabytes(0);

        assert_eq!(chosen.bytes(wgpu::Backend::Vulkan), Some(512 << 20), "a chosen budget wins over the system's");
        assert_eq!(automatic.bytes(wgpu::Backend::Dx12), None, "D3D12 reports the system's budget");
        assert_eq!(automatic.bytes(wgpu::Backend::Metal), Some(FALLBACK_BUDGET_BYTES), "Metal reports none");
    }
}
