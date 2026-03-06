import './globals.css';
import type { ReactNode } from 'react';

export const metadata = {
  title: 'AttentionAtlas',
  description: 'Visualizing and debugging transformer attention in real-time',
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
