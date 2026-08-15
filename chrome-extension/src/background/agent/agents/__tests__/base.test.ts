import { describe, expect, it, vi } from 'vitest';
import { z } from 'zod';
import { BaseAgent } from '../base';
import type { AgentContext } from '../../types';
import type { BasePrompt } from '../../prompts/base';
import type { BaseChatModel } from '@langchain/core/language_models/chat_models';

const testSchema = z.object({
  result: z.string(),
});

class TestAgent extends BaseAgent<typeof testSchema, { result: string }> {
  async execute(): Promise<{ id: string }> {
    return { id: this.id };
  }

  get usesStructuredOutput(): boolean {
    return this.withStructuredOutput;
  }
}

function createMockLlm(modelName: string): BaseChatModel {
  return {
    modelName,
    withStructuredOutput: () => ({
      invoke: async () => ({}),
    }),
    invoke: async () => ({}),
  } as unknown as BaseChatModel;
}

function createContext(): AgentContext {
  return {
    controller: new AbortController(),
    options: {},
  } as unknown as AgentContext;
}

function createAgent(modelName: string): TestAgent {
  return new TestAgent(
    testSchema,
    {
      chatLLM: createMockLlm(modelName),
      context: createContext(),
      prompt: {} as BasePrompt,
    },
    { id: 'test' },
  );
}

describe('BaseAgent structured output selection', () => {
  it('disables structured output for gpt-5 Responses API models', () => {
    const names = ['gpt-5', 'gpt-5-mini', 'gpt-5-nano', 'gpt-5.2', 'gpt-5-pro', 'openai/gpt-5'];
    for (const name of names) {
      expect(createAgent(name).usesStructuredOutput, name).toBe(false);
    }
  });

  it('keeps structured output enabled for gpt-5-chat and other models', () => {
    const names = ['gpt-5-chat', 'gpt-4o', 'gpt-4', 'o3', 'claude-sonnet-4-5'];
    for (const name of names) {
      expect(createAgent(name).usesStructuredOutput, name).toBe(true);
    }
  });
});

describe('BaseAgent structured output recovery', () => {
  it('recovers by manually parsing raw string content when parsed output is missing', async () => {
    const structuredInvoke = vi.fn().mockResolvedValue({
      parsed: undefined,
      raw: { content: '{"result":"hello world"}' },
    });
    const llm = {
      modelName: 'gpt-4o',
      withStructuredOutput: () => ({ invoke: structuredInvoke }),
      invoke: vi.fn(),
    } as unknown as BaseChatModel;
    const agent = new TestAgent(
      testSchema,
      { chatLLM: llm, context: createContext(), prompt: {} as BasePrompt },
      { id: 'test' },
    );

    const result = await agent.invoke([]);
    expect(result).toEqual({ result: 'hello world' });
    expect(structuredInvoke).toHaveBeenCalledTimes(1);
  });

  it('recovers by manually parsing raw content blocks when parsed output is missing', async () => {
    const structuredInvoke = vi.fn().mockResolvedValue({
      parsed: undefined,
      raw: {
        content: [
          { type: 'text', text: '{"result":"from blocks"}' },
          { type: 'image_url', image_url: { url: 'data:image/png;base64,xxx' } },
        ],
      },
    });
    const llm = {
      modelName: 'gpt-4o',
      withStructuredOutput: () => ({ invoke: structuredInvoke }),
      invoke: vi.fn(),
    } as unknown as BaseChatModel;
    const agent = new TestAgent(
      testSchema,
      { chatLLM: llm, context: createContext(), prompt: {} as BasePrompt },
      { id: 'test' },
    );

    const result = await agent.invoke([]);
    expect(result).toEqual({ result: 'from blocks' });
  });

  it('rethrows wrapped error when structured output fails and no raw content is recoverable', async () => {
    const structuredInvoke = vi
      .fn()
      .mockRejectedValue(new Error("Cannot read properties of undefined (reading 'map')"));
    const llm = {
      modelName: 'gpt-4o',
      withStructuredOutput: () => ({ invoke: structuredInvoke }),
      invoke: vi.fn(),
    } as unknown as BaseChatModel;
    const agent = new TestAgent(
      testSchema,
      { chatLLM: llm, context: createContext(), prompt: {} as BasePrompt },
      { id: 'test' },
    );

    await expect(agent.invoke([])).rejects.toThrow('Failed to invoke gpt-4o with structured output');
  });
});

describe('BaseAgent manual JSON extraction path', () => {
  it('uses plain chat invoke with manual JSON extraction for gpt-5 models', async () => {
    const llm = {
      modelName: 'gpt-5',
      withStructuredOutput: vi.fn(),
      invoke: vi.fn().mockResolvedValue({ content: '{"result":"hello"}' }),
    } as unknown as BaseChatModel;
    const agent = new TestAgent(
      testSchema,
      { chatLLM: llm, context: createContext(), prompt: {} as BasePrompt },
      { id: 'test' },
    );

    const result = await agent.invoke([]);
    expect(result).toEqual({ result: 'hello' });
    expect(llm.withStructuredOutput).not.toHaveBeenCalled();
    expect(llm.invoke).toHaveBeenCalledTimes(1);
  });
});
