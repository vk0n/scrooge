import type { MetadataRoute } from "next";

export default function manifest(): MetadataRoute.Manifest {
  return {
    name: "Scrooge",
    short_name: "Scrooge",
    description: "Your Office, Treasury, Market Map and Ledger.",
    start_url: "/",
    display: "standalone",
    background_color: "#d71926",
    theme_color: "#d71926",
    icons: [
      {
        src: "/brand/png/scrooge-app-icon-192.png",
        sizes: "192x192",
        type: "image/png",
        purpose: "any"
      },
      {
        src: "/brand/png/scrooge-app-icon-192.png",
        sizes: "192x192",
        type: "image/png",
        purpose: "maskable"
      },
      {
        src: "/brand/png/scrooge-app-icon-512.png",
        sizes: "512x512",
        type: "image/png",
        purpose: "any"
      },
      {
        src: "/brand/png/scrooge-app-icon-512.png",
        sizes: "512x512",
        type: "image/png",
        purpose: "maskable"
      }
    ]
  };
}
