#!/bin/sh
set -eu

MODE="${1:-immediate}"

apply_live() {
    echo madvise > /sys/kernel/mm/transparent_hugepage/enabled
    sysctl -w vm.swappiness=10 vm.compaction_proactiveness=0 vm.watermark_scale_factor=50 vm.page-cluster=0
    echo manual > /sys/class/drm/card1/device/power_dpm_force_performance_level
    echo 5 > /sys/class/drm/card1/device/pp_power_profile_mode
}

case "$MODE" in
    immediate)
        apply_live
        ;;
    --persist)
        apply_live
        cat <<'EOF' > /etc/sysctl.d/99-strata-vm.conf
vm.swappiness = 10
vm.compaction_proactiveness = 0
vm.watermark_scale_factor = 50
vm.page-cluster = 0
EOF
        echo 'w /sys/kernel/mm/transparent_hugepage/enabled - - - - madvise' > /etc/tmpfiles.d/99-strata-thp.conf
        echo 'ACTION=="add", SUBSYSTEM=="drm", KERNEL=="card[0-9]*", ATTRS{vendor}=="0x1002", ATTRS{device}=="0x747e", ATTR{device/power_dpm_force_performance_level}="manual", ATTR{device/pp_power_profile_mode}="5"' > /etc/udev/rules.d/99-rx7800xt-compute.rules
        mkdir -p /etc/systemd/user.conf.d
        cat <<'EOF' > /etc/systemd/user.conf.d/99-strata-limits.conf
[Manager]
DefaultLimitMEMLOCK=infinity
DefaultLimitNOFILE=524288
EOF
        cat <<'EOF' > /etc/security/limits.d/99-strata-memlock.conf
jamelwa soft memlock unlimited
jamelwa hard memlock unlimited
EOF
        sysctl --system >/dev/null
        systemd-tmpfiles --create /etc/tmpfiles.d/99-strata-thp.conf
        udevadm control --reload-rules
        ;;
    --revert)
        rm -f /etc/sysctl.d/99-strata-vm.conf \
              /etc/tmpfiles.d/99-strata-thp.conf \
              /etc/udev/rules.d/99-rx7800xt-compute.rules \
              /etc/systemd/user.conf.d/99-strata-limits.conf \
              /etc/security/limits.d/99-strata-memlock.conf
        echo always > /sys/kernel/mm/transparent_hugepage/enabled
        sysctl -w vm.swappiness=60 vm.compaction_proactiveness=20 vm.watermark_scale_factor=10 vm.page-cluster=3
        echo auto > /sys/class/drm/card1/device/power_dpm_force_performance_level
        udevadm control --reload-rules
        ;;
    *)
        echo "Usage: sudo sh $0 [immediate|--persist|--revert]" >&2
        exit 2
        ;;
esac

echo "=== VERIFIED LIVE STATE ==="
printf "THP: "; cat /sys/kernel/mm/transparent_hugepage/enabled
printf "GPU DPM: "; cat /sys/class/drm/card1/device/power_dpm_force_performance_level
printf "GPU Profile: "; grep '\*' /sys/class/drm/card1/device/pp_power_profile_mode
sysctl vm.swappiness vm.compaction_proactiveness vm.watermark_scale_factor vm.page-cluster
