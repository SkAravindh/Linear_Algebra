#ifndef LINEARALGEBRA_ITERATOR_H
#define LINEARALGEBRA_ITERATOR_H

// Simple Iterator Class
template <class T>
class Iterator
{
public:
    using valueType = T;
    using referenceType = T&;
    using referenceTypeConst = const T&;
    using pointerType = T*;
    using pointerTypeConst = const T*;

    explicit Iterator(pointerTypeConst data = nullptr) : m_Data(data) {};

    referenceTypeConst operator*() const
    {
        return *m_Data;
    }

    pointerType operator->() const
    {
        return m_Data;
    }

    Iterator& operator++()
    {
        ++m_Data;
        return *this;
    }

    Iterator operator++(int)
    {
        Iterator temp = *this;
        ++(*this);
        return temp;
    }

    Iterator& operator--()
    {
        --m_Data;
        return *this;
    }

    Iterator operator--(int)
    {
        Iterator temp = *this;
        --(*this);
        return temp;
    }

    bool operator == (const Iterator& rhs) const noexcept
    {
        return m_Data == rhs.m_Data;
    }

    bool operator != (const Iterator& rhs) const noexcept
    {
        return m_Data != rhs.m_Data;
    }

    referenceTypeConst operator [] (int index) const
    {
        return *(m_Data + index);
    }
private:
    pointerTypeConst m_Data;
};

#endif //LINEARALGEBRA_ITERATOR_H