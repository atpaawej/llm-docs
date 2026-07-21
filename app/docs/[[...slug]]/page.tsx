import { source } from '../../../source';
import { DocsPage } from 'fumadocs-ui/layouts/docs/page';
import type { Metadata } from 'next';
import { notFound } from 'next/navigation';
import type { TOCItemType } from 'fumadocs-core/toc';
import React from 'react';

export default async function Page({
  params,
}: {
  params: Promise<{ slug?: string[] }>;
}) {
  const sl = (await params).slug;
  const page = source.getPage(sl);
  if (!page) notFound();

  // Access runtime properties from the compiled MDX page
  const { toc, full, body: Body } = page.data as unknown as {
    body: React.ComponentType;
    toc: TOCItemType[];
    full: boolean;
  };

  return (
    <DocsPage toc={toc} full={full}>
      <Body />
    </DocsPage>
  );
}

export async function generateStaticParams() {
  return source.generateParams();
}

export async function generateMetadata({
  params,
}: {
  params: Promise<{ slug?: string[] }>;
}) {
  const slug = (await params).slug;
  const page = source.getPage(slug);
  if (!page) notFound();

  return {
    title: page.data.title ?? 'Untitled',
    description: page.data.description ?? '',
  } satisfies Metadata;
}
