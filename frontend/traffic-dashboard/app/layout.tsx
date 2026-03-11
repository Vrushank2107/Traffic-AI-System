import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "AI Traffic Accident Detection System",
  description:
    "Dashboard for classifying traffic accident videos using an AI model."
};

export default function RootLayout({
  children
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}

