-- The live installer's Hyprland session (reimsos-live-session): every screen at its preferred
-- mode, no animation, blur, shadow or gaps, and no XWayland, which nothing in it needs.
-- Hyprland reads its configuration as Lua (0.57).

hl.monitor({
    output   = "",
    mode     = "preferred",
    position = "auto",
    scale    = "1",
})

hl.config({
    general = {
        border_size = 0,
        gaps_in     = 0,
        gaps_out    = 0,
    },

    decoration = {
        rounding = 0,
        blur = {
            enabled = false,
        },
        shadow = {
            enabled = false,
        },
    },

    animations = {
        enabled = false,
    },

    misc = {
        disable_hyprland_logo    = true,
        disable_splash_rendering = true,
        force_default_wallpaper  = 0,
    },

    xwayland = {
        enabled = false,
    },

    ecosystem = {
        no_update_news  = true,
        no_donation_nag = true,
    },
})

-- Once, when the compositor has started.
hl.on("hyprland.start", function()
    hl.exec_cmd("/usr/local/bin/reimsos-live-installer hyprland")
end)

-- A terminal, for the live system.
hl.bind("SUPER + Return", hl.dsp.exec_cmd("foot"))
