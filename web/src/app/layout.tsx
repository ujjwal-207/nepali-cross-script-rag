import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "NEPSE Cross-Script RAG — Glass-Box Regulatory Inspector",
  description:
    "Citation-grounded Cross-Script Hybrid RAG for Nepali financial regulations (NRB, SEBON, NEPSE, CDSC) across Devanagari, Romanized Nepali, and English.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}
