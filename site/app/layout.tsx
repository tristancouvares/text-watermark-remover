import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import "./globals.css";

const geistSans = Geist({ variable: "--font-geist-sans", subsets: ["latin"] });
const geistMono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"] });

export const metadata: Metadata = {
  title: "Signal Shift — Quality-gated text rewriting",
  description: "An open-source, quality-gated text rewriter inspired by research on the limits of reliable text watermarking.",
  openGraph: {
    title: "Rewrite the signal. Keep the substance.",
    description: "Quality-gated text rewriting with honest verification labels.",
    type: "website",
    images: [{ url: "/signal-shift-social.png", width: 1200, height: 630 }],
  },
  twitter: { card: "summary_large_image", images: ["/signal-shift-social.png"] },
  icons: { icon: "/favicon.svg", shortcut: "/favicon.svg" },
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body className={`${geistSans.variable} ${geistMono.variable}`}>{children}</body>
    </html>
  );
}
