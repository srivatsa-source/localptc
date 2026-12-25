import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "LocalPTC — Live Benchmark & Trace Viewer",
  description:
    "Side-by-side comparison of Standard Sequential Tool Loop vs. LocalPTC Programmatic Tool Calling.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-black text-[#EDEDED] antialiased selection:bg-white/20 selection:text-white">
        {children}
      </body>
    </html>
  );
}
