"use client";

import { forwardRef, useId, type ComponentPropsWithoutRef, type ReactNode } from "react";

type FieldInfo = { label: string; hint?: string; error?: string };
type Control = { id: string; "aria-invalid": boolean; "aria-describedby"?: string };

function Field({ label, hint, error, children, id, description }: FieldInfo & {
  id?: string; description?: string; children: (props: Control) => ReactNode;
}) {
  const generated = useId();
  const control = id ?? generated;
  const describedBy = [description, hint && `${generated}-hint`, error && `${generated}-error`]
    .filter(Boolean).join(" ") || undefined;
  return <div className="sds-field">
    <label htmlFor={control}>{label}</label>
    {children({ id: control, "aria-invalid": !!error, "aria-describedby": describedBy })}
    {hint && <small id={`${generated}-hint`}>{hint}</small>}
    {error && <small id={`${generated}-error`} role="alert">{error}</small>}
  </div>;
}

type InputProps = FieldInfo & Omit<ComponentPropsWithoutRef<"input">, "type"> & {
  type?: "text" | "search" | "password" | "number" | "date" | "email";
};

export const Input = forwardRef<HTMLInputElement, InputProps>(function Input(
  { label, hint, error, ...props }, ref
) {
  return <Field label={label} hint={hint} error={error} id={props.id} description={props["aria-describedby"]}>
    {control => <input {...props} {...control} ref={ref} />}
  </Field>;
});

export const SearchField = forwardRef<HTMLInputElement, Omit<InputProps, "type">>(function SearchField(props, ref) {
  return <Input {...props} type="search" ref={ref} />;
});

export const Select = forwardRef<HTMLSelectElement, FieldInfo & ComponentPropsWithoutRef<"select">>(
  function Select({ label, hint, error, ...props }, ref) {
    return <Field label={label} hint={hint} error={error} id={props.id} description={props["aria-describedby"]}>
      {control => <select {...props} {...control} ref={ref} />}
    </Field>;
  }
);

export function Switch({ label, ...props }: { label: string } &
  Omit<ComponentPropsWithoutRef<"input">, "type" | "role" | "children">) {
  return <label className="sds-switch">
    <input {...props} type="checkbox" role="switch" />
    {label}
  </label>;
}
